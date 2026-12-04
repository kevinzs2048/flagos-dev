"""Verify numerical accuracy of FlagMega Hexagon v81 Native HMX Prefill (Q8_0 & Q4_K)
against CPU TorchEvaluator!
Uses exact HMX-eligible geometry:
  - 4 layers: 3 GDN (vheads=8, kheads=4, key_dim=128) + 1 Full Attn (q_heads=8, kv_heads=2, head_dim=128 -> GQA 4:1)
  - hidden=512, inter=1536, vocab=256, chunk=64, num_blocks=4 (max_seq=256)
Checks both single-chunk prefill (64 tokens) AND 2-chunk prefill (128 tokens) vs TorchEvaluator!
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

OUT_ROOT = Path(r"C:\Users\hj\fm-v81")
PY_X64 = r"C:\Users\hj\.test-venv-3.11-x64\Scripts\python.exe"
PY_ARM64 = r"C:\Users\hj\.test-venv-3.11\Scripts\python.exe"
SDK_MCDM = r"C:\Windows\System32\DriverStore\FileRepository\qcnspmcdm8480.inf_arm64_4feba84cfc7ee278"


def make_accuracy_gguf(path: Path, quant_name: str):
    import gguf
    rng = np.random.default_rng(42)
    qtype = gguf.GGMLQuantizationType.Q8_0 if quant_name == "Q8_0" else gguf.GGMLQuantizationType.Q4_K

    hidden = 512
    inter = 1536
    vocab = 256
    num_layers = 4
    ssm_inner = 1024   # 8 vheads * 128
    ssm_groups = 4     # 4 kheads * 128
    ssm_dt_rank = 8
    conv_kernel = 4
    n_heads = 8
    n_kv_heads = 2     # 8 / 2 = 4 -> HMX attention_prefill_hmx eligible!
    head_dim = 128     # % 64 == 0 -> HMX attention_prefill_hmx eligible!
    rotary_dim = 64
    conv_dim = ssm_inner + 2 * ssm_groups * (ssm_inner // ssm_dt_rank)  # 1024 + 1024 = 2048

    writer = gguf.GGUFWriter(path, arch="qwen35")
    for k, v in {
        "context_length": 512,
        "embedding_length": hidden,
        "feed_forward_length": inter,
        "block_count": num_layers,
        "ssm.inner_size": ssm_inner,
        "ssm.state_size": 128,
        "ssm.group_count": ssm_groups,
        "ssm.time_step_rank": ssm_dt_rank,
        "ssm.conv_kernel": conv_kernel,
        "attention.head_count": n_heads,
        "attention.head_count_kv": n_kv_heads,
        "attention.key_length": head_dim,
        "rope.dimension_count": rotary_dim,
    }.items():
        writer.add_uint32("qwen35." + k, v)
    writer.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32("qwen35.rope.freq_base", 10000000.0)

    def add_q(name: str, rows: int, cols: int, qt=None):
        qt = qt or qtype
        if qt == gguf.GGMLQuantizationType.Q4_K:
            # Valid scaled Q4_K blocks (small scale so activations stay well within FP16 range)
            nb = cols // 256
            out = np.zeros((rows, nb, 144), dtype=np.uint8)
            sc = np.float16(0.02 / np.sqrt(cols))
            out[:, :, 0:2] = np.full((rows, nb), sc, dtype=np.float16).view(np.uint8).reshape(rows, nb, 2)
            out[:, :, 2:4] = np.full((rows, nb), sc * np.float16(0.5), dtype=np.float16).view(np.uint8).reshape(rows, nb, 2)
            out[:, :, 4:16] = rng.integers(1, 16, size=(rows, nb, 12), dtype=np.uint8)
            out[:, :, 16:144] = rng.integers(0, 256, size=(rows, nb, 128), dtype=np.uint8)
            qbytes = out.reshape(rows, nb * 144)
        else:
            w = (rng.standard_normal((rows, cols)) * (0.5 / np.sqrt(cols))).astype(np.float32)
            qbytes = gguf.quants.quantize(w, qt)
        writer.add_tensor(name, qbytes, raw_dtype=qt)

    def add_f32(name: str, shape, val=1.0, scale=0.0):
        arr = np.full(shape, val, dtype=np.float32) if scale == 0.0 else (rng.standard_normal(shape) * scale + val).astype(np.float32)
        writer.add_tensor(name, arr)

    add_q("token_embd.weight", vocab, hidden, gguf.GGMLQuantizationType.Q8_0)
    add_q("output.weight", vocab, hidden, gguf.GGMLQuantizationType.Q8_0)
    add_f32("output_norm.weight", (hidden,), 1.0, 0.05)

    for i in range(num_layers):
        add_f32(f"blk.{i}.attn_norm.weight", (hidden,), 1.0, 0.05)
        add_f32(f"blk.{i}.post_attention_norm.weight", (hidden,), 1.0, 0.05)
        add_q(f"blk.{i}.ffn_gate.weight", inter, hidden)
        add_q(f"blk.{i}.ffn_up.weight", inter, hidden)
        add_q(f"blk.{i}.ffn_down.weight", hidden, inter)
        if i < 3:
            add_q(f"blk.{i}.attn_qkv.weight", conv_dim, hidden)
            add_q(f"blk.{i}.attn_gate.weight", ssm_inner, hidden)
            add_q(f"blk.{i}.ssm_beta.weight", ssm_dt_rank, hidden, gguf.GGMLQuantizationType.Q8_0)
            add_q(f"blk.{i}.ssm_alpha.weight", ssm_dt_rank, hidden, gguf.GGMLQuantizationType.Q8_0)
            add_q(f"blk.{i}.ssm_out.weight", hidden, ssm_inner)
            add_f32(f"blk.{i}.ssm_conv1d.weight", (conv_dim, conv_kernel), 0.0, 0.1)
            add_f32(f"blk.{i}.ssm_a", (ssm_dt_rank,), -1.5, 0.2)
            add_f32(f"blk.{i}.ssm_dt.bias", (ssm_dt_rank,), 0.05, 0.05)
            add_f32(f"blk.{i}.ssm_norm.weight", (128,), 1.0, 0.05)
        else:
            q_size = n_heads * head_dim
            kv_size = n_kv_heads * head_dim
            add_q(f"blk.{i}.attn_q.weight", 2 * q_size, hidden)
            add_q(f"blk.{i}.attn_k.weight", kv_size, hidden)
            add_q(f"blk.{i}.attn_v.weight", kv_size, hidden)
            add_q(f"blk.{i}.attn_output.weight", hidden, q_size)
            add_f32(f"blk.{i}.attn_q_norm.weight", (head_dim,), 1.0, 0.05)
            add_f32(f"blk.{i}.attn_k_norm.weight", (head_dim,), 1.0, 0.05)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def compile_step(quant: str):
    tag = quant.lower()
    gguf_path = OUT_ROOT / f"acc_hmx_{tag}.gguf"
    art_dir = OUT_ROOT / f"art_acc_hmx_{tag}_p64"
    if art_dir.exists():
        shutil.rmtree(art_dir)
    make_accuracy_gguf(gguf_path, quant)
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    cp = GGUFCheckpoint(gguf_path)
    mod = Qwen35DenseImporter(
        cp, layers=(0, 1, 2, 3), num_blocks=4, part=None,
        numerics="hexagon-v73-prefill-fp16-softmax",
        execution_phase="prefill", num_tokens=64, last_logits=True,
    ).import_module()
    compiled = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(mod).module
    write_artifact(compiled, art_dir, target="hexagon-v73", checkpoint=cp, emit_executable=True, codegen_backend="cpp")
    print(f"Compiled accuracy HMX prefill artifact {art_dir}", flush=True)


def verify_step(quant: str):
    import torch
    sys.path.insert(0, str(OUT_ROOT))
    from run_tiny_qwen35_v81 import package_and_sign
    from flagmega.evaluator import TorchEvaluator, create_gdn_state, gdn_state_config
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.ir import RefType
    from flagmega.ir.ops.nn._paged_attention_state import (
        create_paged_attention_state, paged_attention_state_config_from_type,
    )
    from flagmega.serving.hexagon_backend import HexagonPart

    tag = quant.lower()
    gguf_path = OUT_ROOT / f"acc_hmx_{tag}.gguf"
    art_dir = OUT_ROOT / f"art_acc_hmx_{tag}_p64"
    model_so = art_dir / "libflagmega_generated.so"
    stage_dir = OUT_ROOT / f"stage_acc_hmx_{tag}_p64"
    package_and_sign(stage_dir, [OUT_ROOT / "libhexagon_buffer_runner_skel.so", model_so], cat_name=f"acc_{tag}.cat")
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stage_dir};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT_ROOT / "flagmega_hexagon_host.dll")

    # CPU TorchEvaluator reference (runs token-by-token decode OR prefill IR directly!)
    cp = GGUFCheckpoint(gguf_path)
    imp = Qwen35DenseImporter(
        cp, layers=(0, 1, 2, 3), num_blocks=4, part=None,
        numerics="hexagon-v73-prefill-fp16-softmax",
        execution_phase="prefill", num_tokens=64, last_logits=True,
    )
    mod = imp.import_module()
    entry = mod.function_map[mod.entry]

    class GGUFPackedWeightResolver:
        def __init__(self, checkpoint):
            self.cp = checkpoint
            self._cache = {}
        def resolve(self, node):
            key = str(node.attrs["key"])
            if key not in self._cache:
                if self.cp.quantization_of(key) is not None:
                    span = self.cp.tensor_byte_range(key)
                    with span.path.open("rb") as f:
                        f.seek(span.offset)
                        raw = np.frombuffer(f.read(span.nbytes), dtype=np.uint8).copy()
                    shape = tuple(d.fixed_value for d in node.type.shape)
                    self._cache[key] = torch.from_numpy(raw.reshape(shape))
                else:
                    self._cache[key] = self.cp.load_tensor(key, device="cpu")
            return self._cache[key]

    ev = TorchEvaluator(GGUFPackedWeightResolver(cp))
    states = {}
    first_key = mod.node_map[entry.parameters[0]].attrs["name"]
    for p in entry.parameters[1:]:
        node = mod.node_map[p]
        name = node.attrs["name"]
        pt = node.type
        if isinstance(pt, RefType):
            if pt.name == "paged_attention_kv_cache":
                states[name] = create_paged_attention_state(paged_attention_state_config_from_type(pt))
            else:
                states[name] = create_gdn_state(gdn_state_config(imp.config))
        else:
            states[name] = torch.tensor([63], dtype=torch.int32)

    part = HexagonPart(0, art_dir, str(stage_dir / model_so.name))
    try:
        chunks = [
            torch.arange(1, 65, dtype=torch.int64),
            torch.arange(65, 129, dtype=torch.int64),
        ]
        for ci, toks in enumerate(chunks):
            npu_res = part.run(toks)
            npu_logits = dict(zip(part.results, npu_res))["logits"].detach().cpu().float().numpy().reshape(-1)
            inp = {first_key: toks.to(torch.int32)}
            inp.update(states)
            cpu_outs = ev.run(mod, inp)
            cpu_logits = cpu_outs[0].detach().cpu().float().numpy().reshape(-1)
            cos = float(np.dot(npu_logits, cpu_logits) / (np.linalg.norm(npu_logits) * np.linalg.norm(cpu_logits) + 1e-12))
            max_abs = float(np.max(np.abs(npu_logits - cpu_logits)))
            p_cpu = np.exp(cpu_logits - np.max(cpu_logits)); p_cpu /= np.sum(p_cpu)
            p_npu = np.exp(npu_logits - np.max(npu_logits)); p_npu /= np.sum(p_npu)
            kl = float(np.sum(p_cpu * (np.log(p_cpu + 1e-12) - np.log(p_npu + 1e-12))))
            top1_ok = int(np.argmax(npu_logits)) == int(np.argmax(cpu_logits))
            print(
                f"  [{quant} chunk {ci}] NPU HMX vs CPU TorchEvaluator: "
                f"finite={bool(np.all(np.isfinite(npu_logits)))} | cos={cos:.6f} | max_abs={max_abs:.4e} | "
                f"KL={kl:.3e} | top1={'MATCH' if top1_ok else 'MISMATCH'} "
                f"({int(np.argmax(npu_logits))} vs {int(np.argmax(cpu_logits))}) | dsp={part.dsp_us/1000:.2f}ms",
                flush=True,
            )
    finally:
        part.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    quants = sys.argv[2:] or ["Q8_0", "Q4_K"]
    for q in quants:
        if mode == "compile":
            compile_step(q)
        elif mode == "verify":
            verify_step(q)
