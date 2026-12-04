"""Compile & benchmark a 2-layer Qwen3.5-4B-scale model (1 GDN + 1 Full Attention, hidden=2560,
intermediate=9216, heads=16, kv_heads=4, head_dim=256) in Q8_0 and Q4_K on Snapdragon X2 Elite Hexagon v81.
"""
import os
import shutil
import sys
import time
from pathlib import Path

import gguf
import numpy as np

from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.importer import GGUFCheckpoint
from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
from flagmega.options import CompileOptions


def quantize_q4_k_fast(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Fast valid zero-mean Q4_K block generator (valid fp16 scales + nibbles, 144 bytes per 256 weights).
    With scales=0x11 (sc=17, m=17) and uniform nibbles [0..15] (mean 7.5):
      E[w] = d * 17 * 7.5 - dmin * 17 = 0  when dmin = 7.5 * d (d=0.0004, dmin=0.003 -> w in [-0.051, +0.051]).
    """
    nb = cols // 256
    out = np.zeros((rows, nb, 144), dtype=np.uint8)
    d = np.full((rows, nb), 0.0004, dtype=np.float16)
    dmin = np.full((rows, nb), 0.003, dtype=np.float16)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:4] = dmin.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 4:16] = 0x11
    out[:, :, 16:144] = rng.integers(0, 256, size=(rows, nb, 128), dtype=np.uint8)
    return out.reshape(rows, nb * 144)


def quantize_q8_0_fast(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Fast valid Q8_0 block generator (2B fp16 scale + 32x int8 = 34 bytes per 32 weights)."""
    nb = cols // 32
    out = np.zeros((rows, nb, 34), dtype=np.uint8)
    d = np.full((rows, nb), 0.002, dtype=np.float16)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:34] = rng.integers(-64, 64, size=(rows, nb, 32), dtype=np.int8).view(np.uint8)
    return out.reshape(rows, nb * 34)


def make_4b_scale_gguf(path: Path, quant_name: str):
    """4 layers (3 GDN + 1 Full Attention) at exact Qwen3.5-4B hidden/MLP/attn dimensions."""
    rng = np.random.default_rng(2026)
    qtype = gguf.GGMLQuantizationType.Q8_0 if quant_name == "Q8_0" else gguf.GGMLQuantizationType.Q4_K

    hidden = 2560
    inter = 9216
    vocab = 1024  # small vocab for quick test; decoder layers are 100% real 4B shape
    num_layers = 4  # 1 full Qwen3.5 hybrid block (3 GDN + 1 Full Attn) = 1/8 of 32-layer 4B!
    ssm_inner = 4096
    ssm_groups = 16
    ssm_dt_rank = 32
    conv_kernel = 4
    n_heads = 16
    n_kv_heads = 4
    head_dim = 256
    rotary_dim = 64
    conv_dim = ssm_inner + 2 * ssm_groups * (ssm_inner // ssm_dt_rank)  # 4096 + 2*16*128 = 8192

    writer = gguf.GGUFWriter(path, arch="qwen35")
    meta = {
        "embedding_length": hidden,
        "feed_forward_length": inter,
        "block_count": num_layers,
        "ssm.inner_size": ssm_inner,
        "ssm.group_count": ssm_groups,
        "ssm.time_step_rank": ssm_dt_rank,
        "ssm.conv_kernel": conv_kernel,
        "attention.head_count": n_heads,
        "attention.head_count_kv": n_kv_heads,
        "attention.key_length": head_dim,
        "rope.dimension_count": rotary_dim,
    }
    for k, v in meta.items():
        writer.add_uint32("qwen35." + k, v)
    writer.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32("qwen35.rope.freq_base", 10000000.0)

    def add_q(name: str, rows: int, cols: int, qt=None):
        qt = qt or qtype
        if qt == gguf.GGMLQuantizationType.Q4_K:
            qbytes = quantize_q4_k_fast(rows, cols, rng)
        else:
            qbytes = quantize_q8_0_fast(rows, cols, rng)
        writer.add_tensor(name, qbytes, raw_dtype=qt)

    def add_f32(name: str, shape, val=1.0):
        writer.add_tensor(name, np.full(shape, val, dtype=np.float32))

    add_q("token_embd.weight", vocab, hidden, gguf.GGMLQuantizationType.Q8_0)
    add_q("output.weight", vocab, hidden, gguf.GGMLQuantizationType.Q8_0)
    add_f32("output_norm.weight", (hidden,), 1.0)

    for i in range(num_layers):
        add_f32(f"blk.{i}.attn_norm.weight", (hidden,), 1.0)
        add_f32(f"blk.{i}.post_attention_norm.weight", (hidden,), 1.0)
        add_q(f"blk.{i}.ffn_gate.weight", inter, hidden)
        add_q(f"blk.{i}.ffn_up.weight", inter, hidden)
        add_q(f"blk.{i}.ffn_down.weight", hidden, inter)
        if i < 3:
            add_q(f"blk.{i}.attn_qkv.weight", conv_dim, hidden)
            add_q(f"blk.{i}.attn_gate.weight", ssm_inner, hidden)
            add_q(f"blk.{i}.ssm_beta.weight", ssm_dt_rank, hidden, gguf.GGMLQuantizationType.Q8_0)
            add_q(f"blk.{i}.ssm_alpha.weight", ssm_dt_rank, hidden, gguf.GGMLQuantizationType.Q8_0)
            add_q(f"blk.{i}.ssm_out.weight", hidden, ssm_inner)
            add_f32(f"blk.{i}.ssm_conv1d.weight", (conv_dim, conv_kernel), 0.1)
            add_f32(f"blk.{i}.ssm_a", (ssm_dt_rank,), -1.5)
            add_f32(f"blk.{i}.ssm_dt.bias", (ssm_dt_rank,), 0.05)
            add_f32(f"blk.{i}.ssm_norm.weight", (ssm_inner // ssm_dt_rank,), 1.0)
        else:
            q_size = n_heads * head_dim
            kv_size = n_kv_heads * head_dim
            add_q(f"blk.{i}.attn_q.weight", 2 * q_size, hidden)
            add_q(f"blk.{i}.attn_k.weight", kv_size, hidden)
            add_q(f"blk.{i}.attn_v.weight", kv_size, hidden)
            add_q(f"blk.{i}.attn_output.weight", hidden, q_size)
            add_f32(f"blk.{i}.attn_q_norm.weight", (head_dim,), 1.0)
            add_f32(f"blk.{i}.attn_k_norm.weight", (head_dim,), 1.0)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    out_root = Path(r"C:\Users\hj\fm-v81")
    for quant in (sys.argv[1:] or ["Q8_0", "Q4_K"]):
        tag = quant.lower()
        gguf_path = out_root / f"bench4b_4layers_{tag}.gguf"
        art_dir = out_root / f"art_4b4l_{tag}_v81"
        if art_dir.exists():
            shutil.rmtree(art_dir)
        t0 = time.time()
        print(f"\n=== [4B-scale 4-layer {quant}] Generating GGUF ===", flush=True)
        make_4b_scale_gguf(gguf_path, quant)
        print(f"  GGUF size: {gguf_path.stat().st_size / 1e6:.1f} MB", flush=True)
        cp = GGUFCheckpoint(gguf_path)
        mod = Qwen35DenseImporter(cp, layers=(0, 1, 2, 3), num_blocks=4, part=None, numerics="hexagon-v73-decode").import_module()
        compiled = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(mod).module
        write_artifact(compiled, art_dir, target="hexagon-v73", checkpoint=cp, emit_executable=True, codegen_backend="cpp")
        rdata_mb = (art_dir / "assets" / "rdata.bin").stat().st_size / 1e6
        print(f"=== [4B-scale 4-layer {quant}] Compiled in {time.time()-t0:.1f}s, rdata={rdata_mb:.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
