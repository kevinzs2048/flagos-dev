"""Generate a 4-layer Qwen3.6-35B-A3B (`qwen35moe`, Q4_K) GGUF (exact 1/10 of 40L 35B-A3B:
hidden=2048, num_experts=256, top_k=8, moe_inter=512, shared_inter=512, 3 GDN + 1 Full Attn, ~1.92 GB)
that loads cleanly in BOTH FlagMega AND upstream llama.cpp (`llama-bench.exe -dev HTP0`).
"""
import sys
from pathlib import Path

import gguf
import numpy as np


def quantize_q4_k_2d(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean valid Q4_K matrix (rows, cols//256 * 144) uint8."""
    nb = cols // 256
    out = np.zeros((rows, nb, 144), dtype=np.uint8)
    d = np.full((rows, nb), 0.0004, dtype=np.float16)
    dmin = np.full((rows, nb), 0.003, dtype=np.float16)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:4] = dmin.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 4:16] = 0x11
    out[:, :, 16:144] = rng.integers(0, 256, size=(rows, nb, 128), dtype=np.uint8)
    return out.reshape(rows, nb * 144)


def quantize_q4_k_3d(experts: int, rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean valid 3D Q4_K stacked expert weights (experts, rows, cols//256 * 144) uint8."""
    nb = cols // 256
    out = np.zeros((experts, rows, nb, 144), dtype=np.uint8)
    d = np.full((experts, rows, nb), 0.0004, dtype=np.float16)
    dmin = np.full((experts, rows, nb), 0.003, dtype=np.float16)
    out[:, :, :, 0:2] = d.view(np.uint8).reshape(experts, rows, nb, 2)
    out[:, :, :, 2:4] = dmin.view(np.uint8).reshape(experts, rows, nb, 2)
    out[:, :, :, 4:16] = 0x11
    out[:, :, :, 16:144] = rng.integers(0, 256, size=(experts, rows, nb, 128), dtype=np.uint8)
    return out.reshape(experts, rows, nb * 144)


def quantize_q8_0_2d(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    nb = cols // 32
    out = np.zeros((rows, nb, 34), dtype=np.uint8)
    d = np.full((rows, nb), 0.001, dtype=np.float16)
    out[:, :, 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:34] = rng.integers(-64, 64, size=(rows, nb, 32), dtype=np.int8).view(np.uint8)
    return out.reshape(rows, nb * 34)


def make_35b_moe_gguf(path: Path, num_layers: int = 4, context_length: int = 8192):
    rng = np.random.default_rng(3503)
    arch = "qwen35moe"

    hidden = 2048
    vocab = 1024
    num_experts = 256
    top_k = 8
    moe_inter = 512
    shared_inter = 512
    ssm_inner = 4096
    ssm_groups = 16
    ssm_dt_rank = 32
    ssm_state = ssm_inner // ssm_dt_rank  # 128
    conv_kernel = 4
    n_heads = 16
    n_kv_heads = 2
    head_dim = 256
    rotary_dim = 64
    conv_dim = ssm_inner + 2 * ssm_groups * ssm_state  # 8192

    writer = gguf.GGUFWriter(path, arch=arch)
    writer.add_name(f"qwen36-35b-a3b-{num_layers}layer-q4_k")
    writer.add_uint32(f"{arch}.context_length", context_length)
    writer.add_uint32(f"{arch}.embedding_length", hidden)
    writer.add_uint32(f"{arch}.block_count", num_layers)
    writer.add_uint32(f"{arch}.expert_count", num_experts)
    writer.add_uint32(f"{arch}.expert_used_count", top_k)
    writer.add_uint32(f"{arch}.expert_feed_forward_length", moe_inter)
    writer.add_uint32(f"{arch}.expert_shared_feed_forward_length", shared_inter)
    writer.add_uint32(f"{arch}.ssm.inner_size", ssm_inner)
    writer.add_uint32(f"{arch}.ssm.state_size", ssm_state)
    writer.add_uint32(f"{arch}.ssm.group_count", ssm_groups)
    writer.add_uint32(f"{arch}.ssm.time_step_rank", ssm_dt_rank)
    writer.add_uint32(f"{arch}.ssm.conv_kernel", conv_kernel)
    writer.add_uint32(f"{arch}.attention.head_count", n_heads)
    writer.add_uint32(f"{arch}.attention.head_count_kv", n_kv_heads)
    writer.add_uint32(f"{arch}.attention.key_length", head_dim)
    writer.add_uint32(f"{arch}.attention.value_length", head_dim)
    writer.add_uint32(f"{arch}.rope.dimension_count", rotary_dim)
    writer.add_array(f"{arch}.rope.dimension_sections", [11, 11, 10, 0])
    writer.add_uint32(f"{arch}.full_attention_interval", 4)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(f"{arch}.rope.freq_base", 10000000.0)

    writer.add_tokenizer_model("llama")
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_scores([0.0] * vocab)
    writer.add_token_types([1] * vocab)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)

    Q4K = gguf.GGMLQuantizationType.Q4_K
    Q80 = gguf.GGMLQuantizationType.Q8_0

    def add_q4(name: str, rows: int, cols: int):
        writer.add_tensor(name, quantize_q4_k_2d(rows, cols, rng), raw_dtype=Q4K)

    def add_q8(name: str, rows: int, cols: int):
        writer.add_tensor(name, quantize_q8_0_2d(rows, cols, rng), raw_dtype=Q80)

    def add_f32(name: str, shape, val=1.0):
        writer.add_tensor(name, np.full(shape, val, dtype=np.float32))

    def add_f32_rand(name: str, shape, scale=0.02):
        writer.add_tensor(name, rng.normal(0.0, scale, size=shape).astype(np.float32))

    add_q8("token_embd.weight", vocab, hidden)
    add_q8("output.weight", vocab, hidden)
    add_f32("output_norm.weight", (hidden,), 1.0)

    for i in range(num_layers):
        add_f32(f"blk.{i}.attn_norm.weight", (hidden,), 1.0)
        add_f32(f"blk.{i}.post_attention_norm.weight", (hidden,), 1.0)

        # Routed MoE experts (256 experts x 512 x 2048, Q4_K) + router gate (F32)
        add_f32_rand(f"blk.{i}.ffn_gate_inp.weight", (num_experts, hidden), scale=0.05)
        writer.add_tensor(f"blk.{i}.ffn_gate_exps.weight", quantize_q4_k_3d(num_experts, moe_inter, hidden, rng), raw_dtype=Q4K)
        writer.add_tensor(f"blk.{i}.ffn_up_exps.weight", quantize_q4_k_3d(num_experts, moe_inter, hidden, rng), raw_dtype=Q4K)
        writer.add_tensor(f"blk.{i}.ffn_down_exps.weight", quantize_q4_k_3d(num_experts, hidden, moe_inter, rng), raw_dtype=Q4K)

        # Shared expert + sigmoid gate
        add_f32_rand(f"blk.{i}.ffn_gate_inp_shexp.weight", (hidden,), scale=0.05)
        add_q4(f"blk.{i}.ffn_gate_shexp.weight", shared_inter, hidden)
        add_q4(f"blk.{i}.ffn_up_shexp.weight", shared_inter, hidden)
        add_q4(f"blk.{i}.ffn_down_shexp.weight", hidden, shared_inter)

        if (i + 1) % 4 != 0:
            add_q4(f"blk.{i}.attn_qkv.weight", conv_dim, hidden)
            add_q4(f"blk.{i}.attn_gate.weight", ssm_inner, hidden)
            add_q8(f"blk.{i}.ssm_beta.weight", ssm_dt_rank, hidden)
            add_q8(f"blk.{i}.ssm_alpha.weight", ssm_dt_rank, hidden)
            add_q4(f"blk.{i}.ssm_out.weight", hidden, ssm_inner)
            add_f32(f"blk.{i}.ssm_conv1d.weight", (conv_dim, conv_kernel), 0.1)
            add_f32(f"blk.{i}.ssm_a", (ssm_dt_rank,), -1.5)
            add_f32(f"blk.{i}.ssm_dt.bias", (ssm_dt_rank,), 0.05)
            add_f32(f"blk.{i}.ssm_norm.weight", (ssm_state,), 1.0)
        else:
            q_size = n_heads * head_dim
            kv_size = n_kv_heads * head_dim
            add_q4(f"blk.{i}.attn_q.weight", 2 * q_size, hidden)
            add_q4(f"blk.{i}.attn_k.weight", kv_size, hidden)
            add_q4(f"blk.{i}.attn_v.weight", kv_size, hidden)
            add_q4(f"blk.{i}.attn_output.weight", hidden, q_size)
            add_f32(f"blk.{i}.attn_q_norm.weight", (head_dim,), 1.0)
            add_f32(f"blk.{i}.attn_k_norm.weight", (head_dim,), 1.0)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    out = Path(r"C:\Users\hj\fm-v81\shared_35b_a3b_4l_q4_k.gguf")
    make_35b_moe_gguf(out, num_layers=4, context_length=8192)
