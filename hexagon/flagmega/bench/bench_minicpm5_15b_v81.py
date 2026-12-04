r"""End-to-End Compile, Benchmark & Cross-Engine Verification for MiniCPM5-15B-A2.5B-Q4_K_M on Hexagon v81.

Architecture: minicpm5_moe (28L = 1 Dense + 27 MoE 160E Top-16 + 1 Un-gated Shared Expert,
              32Q/2KV GQA=16, head_dim=128, separate sigmoid attention gate, no QK-norm,
              sigmoid router + exp_probs_b + routed_scaling_factor=3.66, H=2048, vocab=130560).

Usage:
  1. Compile (x64 venv with ortools):
     C:\Users\hj\.test-venv-3.11-x64\Scripts\python.exe bench_minicpm5_15b_v81.py compile
  2. Benchmark on Hexagon v81 (ARM64 venv):
     C:\Users\hj\.test-venv-3.11\Scripts\python.exe bench_minicpm5_15b_v81.py bench
  3. Cross-Engine Verify vs Independent llama.cpp pure CPU (ARM64 venv):
     C:\Users\hj\.test-venv-3.11\Scripts\python.exe bench_minicpm5_15b_v81.py verify
"""
from __future__ import annotations

import gc
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
GGUF = OUT / "models" / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
WORK = OUT / "art_minicpm5_15b_28l"
STAGE = OUT / "stage_minicpm5_15b_28l"
SO_NAME = "libminicpm5_15b_28l.so"
CAT_NAME = "fmmc515b.cat"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SDK = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
TOOLS = SDK / "tools" / "HEXAGON_Tools" / "21.0.04" / "Tools"

# 6 parts (~1.4-1.6 GB rdata each) -> 12 programs (6 decode + 6 prefill-256) in 1 single .so / 1 cDSP session!
SPLITS = [
    ("p0", "prefix", list(range(0, 5))),     # L0 dense + L1..4 MoE + tok_embd (~1.45 GB)
    ("p1", "middle", list(range(5, 10))),    # L5..9 MoE (~1.55 GB)
    ("p2", "middle", list(range(10, 15))),   # L10..14 MoE (~1.55 GB)
    ("p3", "middle", list(range(15, 20))),   # L15..19 MoE (~1.55 GB)
    ("p4", "middle", list(range(20, 24))),   # L20..23 MoE (~1.24 GB)
    ("p5", "suffix", list(range(24, 28))),   # L24..27 MoE + lm_head (~1.46 GB)
]
BLOCK_SIZE = 256
NUM_BLOCKS = 16  # 4096 context
PREFILL_CHUNK = 256


def do_compile(force: bool = False, skip_link: bool = False) -> None:
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    def _stub(source, output, **kwargs):
        p = Path(output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x7fELF")
        return p
    cpp_pkg.build_cpp_package = _stub

    os.environ["HEXAGON_SDK_ROOT"] = str(SDK)
    os.environ["HEXAGON_TOOLS_ROOT"] = str(TOOLS)
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    WORK.mkdir(parents=True, exist_ok=True)
    rdata_cache = WORK / "rdata_cache"
    rdata_cache.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"=== Compiling MiniCPM5-15B-A2.5B (28L, 6 parts x Dec+PF{PREFILL_CHUNK}) ===", flush=True)
    ckpt = GGUFCheckpoint(GGUF)
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")

    sources: list[Path] = []
    for phase_tag, phase, nt in [("dec", "decode", 1), (f"pf{PREFILL_CHUNK}", "prefill", PREFILL_CHUNK)]:
        for pname, role, layers in SPLITS:
            out_dir = WORK / f"{phase_tag}_{pname}"
            src_path = out_dir / "generated_kernels.cpp"
            if force or not src_path.is_file() or not (out_dir / "artifact.json").is_file():
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                t0 = time.perf_counter()
                imp = Qwen35DenseImporter(
                    ckpt,
                    layers=layers,
                    part=role,
                    execution_phase=phase,
                    num_tokens=nt,
                    block_size=BLOCK_SIZE,
                    num_blocks=NUM_BLOCKS,
                    numerics="hexagon-v73-decode" if phase == "decode" else "hexagon-v73-prefill-fp16-softmax",
                    last_logits=(phase == "prefill" and role == "suffix"),
                )
                mod = imp.import_module()
                compiled = Compiler(opts).compile(mod).module
                write_artifact(
                    compiled,
                    out_dir,
                    target="hexagon-v73",
                    checkpoint=ckpt,
                    emit_executable=True,
                    codegen_backend="cpp",
                    rdata_cache_dir=rdata_cache,
                )
                del imp, mod, compiled
                gc.collect()
                print(
                    f"  compiled {phase_tag}_{pname} (role={role}, layers={layers[0]}..{layers[-1]}) "
                    f"in {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            else:
                print(f"  reusing  {phase_tag}_{pname}", flush=True)
            sources.append(src_path)

    so_path = WORK / SO_NAME
    if skip_link and so_path.is_file():
        print(f"  reusing existing {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB) | TOTAL={time.perf_counter()-t_all:.1f}s", flush=True)
        return
    tl = time.perf_counter()
    build_hexagon_program_library(sources, so_path)
    print(
        f"  linked {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} programs) "
        f"in {time.perf_counter()-tl:.1f}s | TOTAL={time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def _open_backend():
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    so_path = WORK / SO_NAME
    package_and_sign(STAGE, [SKEL, so_path], cat_name=CAT_NAME)
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{STAGE};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "1"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in SPLITS]
    pf_dirs = [WORK / f"pf{PREFILL_CHUNK}_{pname}" for pname, _, _ in SPLITS]
    return HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(str(STAGE / SO_NAME), list(range(len(SPLITS))))],
    )


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def do_bench() -> None:
    backend = _open_backend()
    try:
        info = backend.info()
        print(
            f"=== MiniCPM5-15B-A2.5B (28L, Q4_K_M) Hexagon v81 BENCH ===\n"
            f"  load={info['load_ms']/1000:.2f}s | prepare={backend.prepare_ms/1000:.2f}s | parts={len(SPLITS)}",
            flush=True,
        )
        # Warmup 4 decode tokens + 1 prefill chunk (triggers in-place panel repacking once)
        backend.reset()
        tok = 785
        for _ in range(4):
            backend.append(tok)
            tok = int(backend.token.item())
        backend.reset()
        backend.prefill([(i * 31 + 17) % 10000 for i in range(PREFILL_CHUNK)])

        # 1. Decode tg32 (3 reps) & tg128 (1 rep)
        for label, n_tok, reps in [("tg32", 32, 3), ("tg128", 128, 1)]:
            best_d = 1e9
            for r in range(reps):
                backend.reset()
                tok = 785
                d_us, h_us = [], []
                for _ in range(n_tok):
                    backend.append(tok)
                    d_us.append(sum(p.dsp_us for p in backend.parts))
                    h_us.append(sum(p.host_us for p in backend.parts))
                    tok = int(backend.token.item())
                d_ms = float(np.mean(d_us)) / 1000.0
                h_ms = float(np.mean(h_us)) / 1000.0
                min_ms = float(np.min(d_us)) / 1000.0
                best_d = min(best_d, d_ms)
                print(
                    f"  [{label} rep {r+1}] DSP avg={d_ms:.2f} ms ({1000/d_ms:.2f} tok/s, peak {min_ms:.2f} ms / {1000/min_ms:.2f}) | "
                    f"Host avg={h_ms:.2f} ms ({1000/h_ms:.2f} tok/s) | fin={bool(torch.isfinite(backend.logits).all().item())}",
                    flush=True,
                )

        # 2. Native HMX Prefill pp256 / pp512 / pp1024
        for plen in (256, 512, 1024):
            prompt = [(i * 37 + 11) % 30000 for i in range(plen)]
            backend.reset()
            t0 = time.perf_counter()
            backend.prefill(prompt)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"  [pp{plen}] wall={wall_ms:.2f} ms ({plen*1000.0/wall_ms:.1f} tok/s) | "
                f"top1={int(backend.token.item())} | fin={bool(torch.isfinite(backend.logits).all().item())}",
                flush=True,
            )

        # 3. Self-consistency: pf256 vs step-by-step dec256
        prompt256 = [(i * 29 + 5) % 20000 for i in range(256)]
        backend.reset()
        backend.prefill(prompt256)
        pf_lg = backend.logits.float().cpu().numpy().copy()

        backend.reset()
        for t in prompt256:
            backend.append(t)
        dec_lg = backend.logits.float().cpu().numpy().copy()
        c = _cos(pf_lg, dec_lg)
        t_pf, t_dec = int(np.argmax(pf_lg)), int(np.argmax(dec_lg))
        print(
            f"  [Self-Consistency pf256 vs dec256] cos={c:.6f} | top1={t_pf} vs {t_dec} "
            f"({'MATCH' if t_pf == t_dec else 'DIFF'})",
            flush=True,
        )
    finally:
        backend.close()


def do_verify() -> None:
    from llamacpp_flagmega_hybrid import LlamaPrefillClient

    corpus_text = (
        "Modern neural processing units achieve high inference efficiency by balancing compute throughput "
        "with memory bandwidth across tightly coupled on-chip scratchpad memory and external LPDDR5X DRAM. "
        "In autoregressive large language model decoding, each token reads billions of quantized parameters "
        "once per step, making memory-streaming pipelines and fused activation quantization essential.\n\n"
        "```python\n"
        "def compute_scaled_dot_product_attention(query, key, value, scale):\n"
        "    scores = matmul(query, transpose(key)) * scale\n"
        "    max_score = reduce_max(scores, axis=-1, keepdims=True)\n"
        "    exp_scores = exp(scores - max_score)\n"
        "    weights = exp_scores / reduce_sum(exp_scores, axis=-1, keepdims=True)\n"
        "    return matmul(weights, value)\n\n"
        "def gated_delta_net_step(state, key, query, value, decay, beta):\n"
        "    decayed = state * decay\n"
        "    recalled = matmul(decayed, key)\n"
        "    delta = (value - recalled) * beta\n"
        "    next_state = decayed + outer(key, delta)\n"
        "    return matmul(next_state, query), next_state\n"
        "```\n\n"
        "Problem: A train travels 180 kilometers in 2 hours and 15 minutes, then increases its speed by "
        "20 percent for the next 90 minutes. What is the total distance traveled?\n"
        "Solution: First, convert 2 hours and 15 minutes to 2.25 hours. The initial speed is "
        "180 / 2.25 = 80 km/h. Increasing by 20 percent gives 80 * 1.2 = 96 km/h. Over 1.5 hours, "
        "the train covers 96 * 1.5 = 144 km. Therefore, the total distance is 180 + 144 = 324 kilometers.\n\n"
        "In hybrid transformer architectures combining linear recurrent Gated DeltaNet blocks with "
        "grouped-query full attention layers, speculative decoding requires exact state rollback for both "
        "the paged KV cache and the recurrent matrix state so that every accepted token matches standard "
        "greedy autoregressive decoding bit for bit without precision drift across long conversations."
    )
    prompt_text = (
        "<|im_start|>user\n"
        "Explain how a sparse Mixture-of-Experts transformer works and why it speeds up inference on edge NPUs. "
        "Include a brief explanation of routing weights, shared experts, and grouped-query attention. "
        "Keep the explanation technically accurate and clear.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    # Phase 1: llama.cpp pure CPU ground truth (140 tokens decode + 256 tokens prefill on natural multi-domain corpus)
    print("=== Phase 1: Independent llama.cpp Pure CPU Reference ===", flush=True)
    lc = LlamaPrefillClient(GGUF, n_ctx=1024, n_batch=256, n_ubatch=256, n_gpu_layers=0, n_threads=8, dev_name="CPU", no_host=False)
    try:
        corpus_toks = lc.tokenize(corpus_text, add_special=True)
        base_toks = lc.tokenize(prompt_text, add_special=True)
        toks_140 = corpus_toks[:140]  # crosses kv_len=128 (tests both HVX & HMX decode attention!)
        toks_256 = corpus_toks[:256]
        print(f"  corpus len={len(corpus_toks)}, chat prompt len={len(base_toks)}, test streams: dec={len(toks_140)} tok, pf={len(toks_256)} tok", flush=True)

        # Teacher-forced 140-token step-by-step decode on llama.cpp CPU
        lc.clear()
        lc_dec_logits = []
        t0 = time.perf_counter()
        for pos, tid in enumerate(toks_140):
            _, lg, _ = lc.decode_step(tid, pos, need_logits=True)
            lc_dec_logits.append(lg.copy())
        print(f"  llama.cpp CPU dec140 done in {time.perf_counter()-t0:.1f}s", flush=True)

        # Prefill 256 tokens on llama.cpp CPU
        lc.clear()
        t0 = time.perf_counter()
        lc_pf_tok, lc_pf_logits, _ = lc.prefill(toks_256, need_logits=True)
        lc_pf_logits = lc_pf_logits.copy()
        print(f"  llama.cpp CPU pf256 done in {time.perf_counter()-t0:.1f}s (top1={lc_pf_tok})", flush=True)

        # Also save a readable 32-token greedy generation preview from llama.cpp
        lc.clear()
        gen_tok, _, _ = lc.prefill(base_toks, need_logits=False)
        lc_gen = [gen_tok]
        for s in range(31):
            gen_tok, _, _ = lc.decode_step(gen_tok, len(base_toks) + s, need_logits=False)
            lc_gen.append(gen_tok)
        lc_gen_text = lc.detokenize(lc_gen)
        detok_map = {t: lc.detokenize([t]) for t in set(lc_gen)}
    finally:
        lc.close()
    gc.collect()

    # Phase 2: FlagMega Hexagon v81
    print("\n=== Phase 2: FlagMega Hexagon v81 Full-Vocab Cross-Engine Audit ===", flush=True)
    backend = _open_backend()
    try:
        # 1. Teacher-forced 140-token Decode
        backend.reset()
        coss, kls = [], []
        top1_hit, top5_hit = 0, 0
        nll_fm, nll_lc = 0.0, 0.0
        for pos, tid in enumerate(toks_140):
            backend.append(tid)
            fm_lg = backend.logits.float().cpu().numpy().reshape(-1)
            lc_lg = lc_dec_logits[pos].reshape(-1)
            coss.append(_cos(fm_lg, lc_lg))
            # Softmax KL(lc || fm)
            a = lc_lg - np.max(lc_lg)
            pa = np.exp(a); pa /= np.sum(pa)
            b = fm_lg - np.max(fm_lg)
            log_pb = b - math.log(float(np.sum(np.exp(b))))
            log_pa = a - math.log(float(np.sum(np.exp(a))))
            kls.append(float(np.sum(pa * (log_pa - log_pb))))
            t1_fm, t1_lc = int(np.argmax(fm_lg)), int(np.argmax(lc_lg))
            if t1_fm == t1_lc:
                top1_hit += 1
            if t1_lc in np.argpartition(fm_lg, -5)[-5:]:
                top5_hit += 1
            if pos + 1 < len(toks_140):
                nxt = toks_140[pos + 1]
                nll_lc -= float(log_pa[nxt])
                nll_fm -= float(log_pb[nxt])
        ppl_lc = math.exp(nll_lc / (len(toks_140) - 1))
        ppl_fm = math.exp(nll_fm / (len(toks_140) - 1))
        dppl = abs(ppl_fm - ppl_lc) / ppl_lc * 100.0
        print(
            f"  [Decode 140 tok vs llama.cpp CPU]\n"
            f"    mean_cos={np.mean(coss):.6f} | min_cos={np.min(coss):.6f} | mean_KL={np.mean(kls):.5f}\n"
            f"    Top-1={top1_hit}/{len(toks_140)} ({100*top1_hit/len(toks_140):.1f}%) | "
            f"Top-5={top5_hit}/{len(toks_140)} ({100*top5_hit/len(toks_140):.1f}%)\n"
            f"    PPL: FlagMega={ppl_fm:.4f} vs llama.cpp={ppl_lc:.4f} (ΔPPL={dppl:.3f}%)",
            flush=True,
        )

        # 2. Native HMX Prefill 256 tokens
        backend.reset()
        backend.prefill(toks_256)
        fm_pf = backend.logits.float().cpu().numpy().reshape(-1).copy()
        lc_pf_flat = lc_pf_logits.reshape(-1)
        c_pf = _cos(fm_pf, lc_pf_flat)
        a = lc_pf_flat - np.max(lc_pf_flat)
        pa = np.exp(a); pa /= np.sum(pa)
        log_pa = a - math.log(float(np.sum(np.exp(a))))
        b = fm_pf - np.max(fm_pf)
        log_pb = b - math.log(float(np.sum(np.exp(b))))
        kl_pf = float(np.sum(pa * (log_pa - log_pb)))
        t1_pf_fm = int(np.argmax(fm_pf))
        print(
            f"  [Native Prefill pf256 vs llama.cpp CPU]\n"
            f"    cos={c_pf:.6f} | KL={kl_pf:.5f} | Top-1={t1_pf_fm} vs {lc_pf_tok} "
            f"({'MATCH' if t1_pf_fm == lc_pf_tok else 'DIFF'})",
            flush=True,
        )

        # 3. Free greedy generation on the real prompt
        backend.reset()
        backend.prefill(base_toks)
        fm_gen = [int(backend.token.item())]
        for _ in range(31):
            backend.append(fm_gen[-1])
            fm_gen.append(int(backend.token.item()))
        same_gen = sum(1 for x, y in zip(fm_gen, lc_gen) if x == y)
        print(f"  [Real Prompt 32-tok Greedy Gen] exact token match vs llama.cpp CPU: {same_gen}/32", flush=True)
        print(f"    llama.cpp CPU: {lc_gen_text!r}", flush=True)
        print(f"    FlagMega ids : {fm_gen[:16]} vs lc {lc_gen[:16]}", flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if cmd == "compile":
        do_compile(force=("--force" in sys.argv), skip_link=("--no-link" in sys.argv))
    elif cmd == "bench":
        do_bench()
    elif cmd == "verify":
        do_verify()
    else:
        raise SystemExit(f"Unknown command: {cmd}")
