"""Generate 4-layer Qwen3.5-4B-scale GGUFs (Q8_0 and Q4_K) that load cleanly in BOTH
FlagMega AND upstream llama.cpp (llama-bench -dev HTP0) for 100% apples-to-apples comparison!
"""
import sys
from pathlib import Path

import gguf
import numpy as np

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from build_4b_4layer_bench import quantize_q4_k_fast, quantize_q8_0_fast


def make_shared_4b_gguf(path: Path, quant_name: str, context_length: int = 32768):
    rng = np.random.default_rng(2026)
    qtype = gguf.GGMLQuantizationType.Q8_0 if quant_name.upper() == "Q8_0" else gguf.GGMLQuantizationType.Q4_K

    hidden = 2560
    inter = 9216
    vocab = 1024
    num_layers = 4
    ssm_inner = 4096
    ssm_groups = 16
    ssm_dt_rank = 32
    ssm_state = ssm_inner // ssm_dt_rank  # 128
    conv_kernel = 4
    n_heads = 16
    n_kv_heads = 4
    head_dim = 256
    rotary_dim = 64
    conv_dim = ssm_inner + 2 * ssm_groups * ssm_state  # 8192

    writer = gguf.GGUFWriter(path, arch="qwen35")
    writer.add_name(f"qwen35-4b-4layer-{quant_name.lower()}")
    writer.add_uint32("qwen35.context_length", context_length)
    writer.add_uint32("qwen35.embedding_length", hidden)
    writer.add_uint32("qwen35.feed_forward_length", inter)
    writer.add_uint32("qwen35.block_count", num_layers)
    writer.add_uint32("qwen35.ssm.inner_size", ssm_inner)
    writer.add_uint32("qwen35.ssm.state_size", ssm_state)
    writer.add_uint32("qwen35.ssm.group_count", ssm_groups)
    writer.add_uint32("qwen35.ssm.time_step_rank", ssm_dt_rank)
    writer.add_uint32("qwen35.ssm.conv_kernel", conv_kernel)
    writer.add_uint32("qwen35.attention.head_count", n_heads)
    writer.add_uint32("qwen35.attention.head_count_kv", n_kv_heads)
    writer.add_uint32("qwen35.attention.key_length", head_dim)
    writer.add_uint32("qwen35.attention.value_length", head_dim)
    writer.add_uint32("qwen35.rope.dimension_count", rotary_dim)
    writer.add_array("qwen35.rope.dimension_sections", [11, 11, 10, 0])
    writer.add_uint32("qwen35.full_attention_interval", 4)
    writer.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32("qwen35.rope.freq_base", 10000000.0)

    # Minimal valid tokenizer metadata for llama-bench
    writer.add_tokenizer_model("llama")
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_scores([0.0] * vocab)
    writer.add_token_types([1] * vocab)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)

    def add_q(name: str, rows: int, cols: int, qt=None):
        qt = qt or qtype
        qbytes = quantize_q4_k_fast(rows, cols, rng) if qt == gguf.GGMLQuantizationType.Q4_K else quantize_q8_0_fast(rows, cols, rng)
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
            add_f32(f"blk.{i}.ssm_norm.weight", (ssm_state,), 1.0)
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
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    out_root = Path(r"C:\Users\hj\fm-v81")
    for q in (sys.argv[1:] or ["Q8_0", "Q4_K"]):
        make_shared_4b_gguf(out_root / f"shared_4b4l_{q.lower()}.gguf", q)
