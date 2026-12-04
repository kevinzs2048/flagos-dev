"""Build tiny 4-layer hybrid Qwen3.5 GGUF models (Q8_0 & Q4_K) through FlagMega's full compiler
targeting Hexagon v81 (hexagon-clang++ 21.0.04 -mv81) on Windows, and save CPU reference logits.
"""
import os
import sys
import time
from pathlib import Path

import gguf
import numpy as np
import torch

from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.importer import GGUFCheckpoint
from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
from flagmega.options import CompileOptions


def make_tiny_qwen35_gguf(path: Path, quant_name: str, seed: int = 1234) -> Path:
    """Create a valid 4-layer hybrid Qwen3.5 GGUF (3 GDN + 1 full_attention) with real quantized weights."""
    rng = np.random.default_rng(seed)
    qtype = (
        gguf.GGMLQuantizationType.Q8_0
        if quant_name == "Q8_0"
        else gguf.GGMLQuantizationType.Q4_K
    )

    hidden = 256
    inter = 512
    vocab = 256
    num_layers = 4
    ssm_inner = 256
    ssm_groups = 2
    ssm_dt_rank = 2
    conv_kernel = 4
    n_heads = 4
    n_kv_heads = 2
    head_dim = 64
    rotary_dim = 16
    conv_dim = ssm_inner + 2 * ssm_groups * (ssm_inner // ssm_dt_rank)  # 256 + 2*2*128 = 768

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

    def quantize_q4_k(w: np.ndarray) -> np.ndarray:
        """Simple valid GGML Q4_K block quantizer (256 weights -> 144 bytes per block)."""
        rows, cols = w.shape
        assert cols % 256 == 0
        nb = cols // 256
        out = np.zeros((rows, nb, 144), dtype=np.uint8)
        blocks = w.reshape(rows, nb, 8, 32)
        mins = np.min(blocks, axis=-1)
        maxs = np.max(blocks, axis=-1)
        sub_min = np.maximum(-mins, 0.0)
        sub_scale = np.maximum((maxs - (-sub_min)) / 15.0, 1e-8)
        d = np.maximum(np.max(sub_scale, axis=-1) / 63.0, 1e-8).astype(np.float16)
        dmin = np.maximum(np.max(sub_min, axis=-1) / 63.0, 1e-8).astype(np.float16)
        sc = np.clip(np.round(sub_scale / d[..., None].astype(np.float32)), 0, 63).astype(np.uint8)
        mn = np.clip(np.round(sub_min / dmin[..., None].astype(np.float32)), 0, 63).astype(np.uint8)
        # Write d, dmin
        out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
        out[:, :, 2:4] = dmin.view(np.uint8).reshape(rows, nb, 2)
        # Pack 8x 6-bit sc and 8x 6-bit mn into 12 bytes
        out[:, :, 4:8] = (sc[:, :, 0:4] & 0x3F) | ((sc[:, :, 4:8] >> 4) << 6)
        out[:, :, 8:12] = (mn[:, :, 0:4] & 0x3F) | ((mn[:, :, 4:8] >> 4) << 6)
        out[:, :, 12:16] = (sc[:, :, 4:8] & 0x0F) | ((mn[:, :, 4:8] & 0x0F) << 4)
        # Quantize 4-bit nibbles
        eff_scale = d[..., None].astype(np.float32) * sc.astype(np.float32)
        eff_min = dmin[..., None].astype(np.float32) * mn.astype(np.float32)
        q = np.clip(np.round((blocks + eff_min[..., None]) / np.maximum(eff_scale[..., None], 1e-8)), 0, 15).astype(np.uint8)
        # Pack 4 pairs of 32-element sub-blocks into 128 bytes
        for g in range(4):
            lo = q[:, :, 2 * g, :]
            hi = q[:, :, 2 * g + 1, :]
            out[:, :, 16 + g * 32 : 16 + (g + 1) * 32] = lo | (hi << 4)
        return out.reshape(rows, nb * 144)

    def add_q(name: str, rows: int, cols: int, qt=None, scale: float = 0.04):
        qt = qt or qtype
        w = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        if qt == gguf.GGMLQuantizationType.Q4_K:
            qbytes = quantize_q4_k(w)
        else:
            qbytes = gguf.quants.quantize(w, qt)
        writer.add_tensor(name, qbytes, raw_dtype=qt)

    def add_f32(name: str, arr: np.ndarray):
        writer.add_tensor(name, arr.astype(np.float32))

    # Embedding & LM head (use Q8_0 for embedding/lm_head if Q4_K or same qtype)
    add_q("token_embd.weight", vocab, hidden, gguf.GGMLQuantizationType.Q8_0, scale=0.2)
    add_q("output.weight", vocab, hidden, gguf.GGMLQuantizationType.Q8_0, scale=0.05)
    add_f32("output_norm.weight", rng.uniform(0.8, 1.2, size=(hidden,)))

    for i in range(num_layers):
        add_f32(f"blk.{i}.attn_norm.weight", rng.uniform(0.8, 1.2, size=(hidden,)))
        add_f32(f"blk.{i}.post_attention_norm.weight", rng.uniform(0.8, 1.2, size=(hidden,)))
        add_q(f"blk.{i}.ffn_gate.weight", inter, hidden)
        add_q(f"blk.{i}.ffn_up.weight", inter, hidden)
        add_q(f"blk.{i}.ffn_down.weight", hidden, inter)
        if i < 3:
            # GDN (linear_attention)
            add_q(f"blk.{i}.attn_qkv.weight", conv_dim, hidden)
            add_q(f"blk.{i}.attn_gate.weight", ssm_inner, hidden)
            add_q(f"blk.{i}.ssm_beta.weight", ssm_dt_rank, hidden, gguf.GGMLQuantizationType.Q8_0)
            add_q(f"blk.{i}.ssm_alpha.weight", ssm_dt_rank, hidden, gguf.GGMLQuantizationType.Q8_0)
            add_q(f"blk.{i}.ssm_out.weight", hidden, ssm_inner)
            add_f32(f"blk.{i}.ssm_conv1d.weight", rng.uniform(-0.2, 0.2, size=(conv_dim, conv_kernel)))
            add_f32(f"blk.{i}.ssm_a", -rng.uniform(0.5, 2.5, size=(ssm_dt_rank,)))
            add_f32(f"blk.{i}.ssm_dt.bias", rng.uniform(-0.2, 0.2, size=(ssm_dt_rank,)))
            add_f32(f"blk.{i}.ssm_norm.weight", rng.uniform(0.8, 1.2, size=(ssm_inner // ssm_dt_rank,)))
        else:
            # Full attention
            q_size = n_heads * head_dim
            kv_size = n_kv_heads * head_dim
            add_q(f"blk.{i}.attn_q.weight", 2 * q_size, hidden)
            add_q(f"blk.{i}.attn_k.weight", kv_size, hidden)
            add_q(f"blk.{i}.attn_v.weight", kv_size, hidden)
            add_q(f"blk.{i}.attn_output.weight", hidden, q_size)
            add_f32(f"blk.{i}.attn_q_norm.weight", rng.uniform(0.8, 1.2, size=(head_dim,)))
            add_f32(f"blk.{i}.attn_k_norm.weight", rng.uniform(0.8, 1.2, size=(head_dim,)))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def build_variant(out_root: Path, quant_name: str):
    tag = quant_name.lower()
    gguf_path = out_root / f"tiny_qwen35_{tag}.gguf"
    art_dir = out_root / f"art_{tag}_v81"
    if art_dir.exists():
        import shutil
        shutil.rmtree(art_dir)

    t0 = time.time()
    print(f"\n=== [{quant_name}] Generating synthetic 4-layer hybrid Qwen3.5 GGUF ===", flush=True)
    make_tiny_qwen35_gguf(gguf_path, quant_name)
    cp = GGUFCheckpoint(gguf_path)

    print(f"=== [{quant_name}] Importing with Qwen35DenseImporter (hexagon-v73-decode) ===", flush=True)
    module = Qwen35DenseImporter(
        cp,
        layers=(0, 1, 2, 3),
        num_blocks=2,
        part=None,
        numerics="hexagon-v73-decode",
    ).import_module()

    print(f"=== [{quant_name}] Compiling with FlagMega Compiler (target=hexagon-v73, arch={os.environ.get('FLAGMEGA_HEXAGON_ARCH')}) ===", flush=True)
    compiled = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(module).module

    print(f"=== [{quant_name}] Writing C++ artifact & compiling Hexagon v81 .so ===", flush=True)
    write_artifact(
        compiled,
        art_dir,
        target="hexagon-v73",
        checkpoint=cp,
        emit_executable=True,
        codegen_backend="cpp",
    )
    elapsed = time.time() - t0
    so_files = list(art_dir.rglob("*.so"))
    print(f"=== [{quant_name}] DONE in {elapsed:.1f}s! Built .so: {so_files} ===", flush=True)

    # Also compute CPU reference logits via FlagMega's Evaluator on 4 tokens!
    try:
        from flagmega.evaluator import ReferenceEvaluator
        from flagmega.ir import RefType
        from flagmega.ir.ops.nn._paged_attention_state import (
            create_paged_attention_state,
            paged_attention_state_config_from_type,
        )

        print(f"=== [{quant_name}] Computing CPU ReferenceEvaluator logits (4 decode steps) ===", flush=True)
        ev = ReferenceEvaluator(checkpoint=cp)
        entry = module.function_map[module.entry]
        states = {}
        for p in entry.parameters[1:]:
            pt = module.node_map[p].type
            if isinstance(pt, RefType):
                if pt.name == "paged_attention_kv_cache":
                    cfg = paged_attention_state_config_from_type(pt)
                    states[p] = create_paged_attention_state(cfg)
                else:
                    # GDN state dict
                    fields = {}
                    for fname, ftype in pt.fields:
                        shape = tuple(d.fixed_value for d in ftype.shape)
                        fields[fname] = torch.zeros(shape, dtype=getattr(torch, ftype.dtype.value))
                    states[p] = fields
        ref_logits = []
        prompt_tokens = [1, 17, 42, 99]
        for tok in prompt_tokens:
            inp = {entry.parameters[0]: torch.tensor([tok], dtype=torch.int64)}
            inp.update(states)
            res = ev.evaluate(module, inp)
            logits = res["logits"].detach().cpu().float().numpy()
            ref_logits.append(logits)
        np.save(art_dir / "ref_logits.npy", np.stack(ref_logits, axis=0))
        print(f"=== [{quant_name}] Saved CPU reference logits shape={np.stack(ref_logits, axis=0).shape} ===", flush=True)
    except Exception as e:
        print(f"=== [{quant_name}] CPU ReferenceEvaluator skipped: {type(e).__name__}: {e} ===", flush=True)


def main():
    out_root = Path(r"C:\Users\hj\fm-v81")
    out_root.mkdir(parents=True, exist_ok=True)
    variants = sys.argv[1:] or ["Q8_0", "Q4_K"]
    for v in variants:
        build_variant(out_root, v)


if __name__ == "__main__":
    main()
