"""Full 40-Layer Qwen3.6-35B-A3B (`UD-Q4_K_S`, 20.89 GB) End-to-End Compilation & Benchmark on Hexagon v81.

Architecture:
  - 14 pipelined parts covering all 40 layers (p0=prefix L0-1, p1..p12=middle 3L each, p13=suffix L38-39)
    so every part's rdata <= 1.65 GB (fits inside a single 32-bit cDSP HAP_mmap window).
  - All 28 programs (14 decode + 14 prefill-256) linked into ONE shared DSP library `lib35b_40l.so`.
  - Runs in ONE single cDSP Session via `FLAGMEGA_HEXAGON_DELAYED_MMAP=1` (`FASTRPC_MAP_FD_DELAYED` +
    per-segment `HAP_mmap`/`HAP_munmap` ~150 us/part + `ftt_hexagon_panel_tag` VA-reuse safety).

Modes:
  compile (x64 Prism venv): compiles all 28 artifacts (emit_executable=False) + links lib35b_40l.so.
  bench   (ARM64 venv):     signs library, loads all 40L in 1 session, runs real text generation,
                            tg32/tg128 Decode, pp256/pp1024/pp4096 Prefill, and 8K Long-Ctx Decode.
"""
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
GGUF_PATH = OUT / "models" / "Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"
WORK = OUT / "art_35b_40l"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"

# 14 parts covering all 40 layers (each part's rdata ~1.35-1.60 GB <= 1.85 GB single-window cap)
PART_SPLITS = [
    ("p0", (0, 1), "prefix"),
    ("p1", (2, 3, 4), "middle"),
    ("p2", (5, 6, 7), "middle"),
    ("p3", (8, 9, 10), "middle"),
    ("p4", (11, 12, 13), "middle"),
    ("p5", (14, 15, 16), "middle"),
    ("p6", (17, 18, 19), "middle"),
    ("p7", (20, 21, 22), "middle"),
    ("p8", (23, 24, 25), "middle"),
    ("p9", (26, 27, 28), "middle"),
    ("p10", (29, 30, 31), "middle"),
    ("p11", (32, 33, 34), "middle"),
    ("p12", (35, 36, 37), "middle"),
    ("p13", (38, 39), "suffix"),
]


def compile_all():
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    if not GGUF_PATH.is_file():
        raise FileNotFoundError(f"Missing full 40L GGUF: {GGUF_PATH}")

    # Skip building 28 throwaway per-artifact .so files; we compile+link all 28 once in parallel into lib35b_40l.so!
    def _stub_build_cpp_package(source, output, **kwargs):
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x7fELF")
        return out_p
    cpp_pkg.build_cpp_package = _stub_build_cpp_package

    WORK.mkdir(parents=True, exist_ok=True)
    rdata_cache = WORK / "rdata_cache"
    rdata_cache.mkdir(parents=True, exist_ok=True)
    ckpt = GGUFCheckpoint(GGUF_PATH)
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")

    specs = []
    for pname, layers, part in PART_SPLITS:
        specs.append((f"dec_{pname}", layers, part, "decode", 1, False, "hexagon-v73-decode"))
    for pname, layers, part in PART_SPLITS:
        specs.append((f"pf256_{pname}", layers, part, "prefill", 256, part == "suffix", "hexagon-v73-prefill-fp16-softmax"))

    sources = []
    t_all = time.perf_counter()
    for name, layers, part, phase, ntok, last_logits, numerics in specs:
        art_dir = WORK / name
        src_path = art_dir / "generated_kernels.cpp"
        if not src_path.is_file() or not (art_dir / "artifact.json").is_file():
            import shutil
            if art_dir.exists():
                shutil.rmtree(art_dir)
            t0 = time.perf_counter()
            imp = Qwen35DenseImporter(
                ckpt,
                layers=layers,
                block_size=256,
                num_blocks=32,  # 8192 context
                numerics=numerics,
                part=part,
                execution_phase=phase,
                num_tokens=ntok,
                last_logits=last_logits,
            )
            mod = imp.import_module()
            compiled = Compiler(opts).compile(mod).module
            write_artifact(
                compiled,
                art_dir,
                target="hexagon-v73",
                checkpoint=ckpt,
                emit_executable=True,
                codegen_backend="cpp",
                rdata_cache_dir=rdata_cache,
            )
            del imp, mod, compiled
            gc.collect()
            print(f"Rendered {name:10s} (layers={layers}) in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            print(f"Reusing  {name:10s} ({src_path})", flush=True)
        sources.append(src_path)

    shared_so = WORK / "lib35b_40l.so"
    t0 = time.perf_counter()
    build_hexagon_program_library(sources, shared_so)
    print(
        f"Linked 28-program 40L DSP library {shared_so} ({shared_so.stat().st_size/1e6:.2f} MB) "
        f"in {time.perf_counter() - t0:.1f}s (total {time.perf_counter() - t_all:.1f}s)",
        flush=True,
    )


def load_vocab(gguf_path: Path):
    from gguf import GGUFReader
    rd = GGUFReader(str(gguf_path), "r")
    toks = []
    f = rd.get_field("tokenizer.ggml.tokens")
    if f is not None:
        for idx in f.data:
            raw = bytes(f.parts[idx])
            toks.append(raw.decode("utf-8", errors="replace"))
    eos = []
    ef = rd.get_field("tokenizer.ggml.eos_token_id")
    if ef is not None:
        eos.append(int(ef.parts[ef.data[0]][0]))
    return toks, eos


def decode_tokens(vocab, ids):
    out = []
    for tid in ids:
        if 0 <= tid < len(vocab):
            s = vocab[tid].replace("\u0120", " ").replace("\u010a", "\n")
            out.append(s)
        else:
            out.append(f"<{tid}>")
    return "".join(out)


def run_bench():
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    shared_so = WORK / "lib35b_40l.so"
    stg = OUT / "stage_35b_40l"
    package_and_sign(stg, [SKEL, shared_so], cat_name="fm35b40l.cat")

    os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
    os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "1"

    staged_so = str(stg / shared_so.name)
    dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
    pf_dirs = [WORK / f"pf256_{pname}" for pname, _, _ in PART_SPLITS]

    t_load0 = time.perf_counter()
    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(staged_so, list(range(len(PART_SPLITS))))],
    )
    try:
        info = backend.info()
        tot_rdata_gb = sum(p["rdata_bytes"] for p in info["parts"]) / 1e9
        print("\n=== FULL 40L SHARED-SESSION PIPELINE INFO ===", flush=True)
        print(
            f"  gpu={info['gpu']} | sessions={info['sessions']} | parts={len(info['parts'])} | "
            f"total_rdata={tot_rdata_gb:.2f} GB | capacity={info['capacity']} | "
            f"load={info['load_ms']/1000:.1f}s | prepare={backend.prepare_ms/1000:.1f}s",
            flush=True,
        )
        for pi, pinfo in enumerate(info["parts"]):
            print(f"  part {pi:2d}: layers={pinfo['layers']} | rdata={pinfo['rdata_bytes']/1e6:6.1f} MB", flush=True)

        # 1. Real Text Generation Sanity Check (greedy decode from real prompt tokens)
        vocab, eos_ids = load_vocab(GGUF_PATH)
        tok_to_id = {t: i for i, t in enumerate(vocab)}
        prompt_words = ["Explain", " what", " a", " Qualcomm", " Hexagon", " DSP", " is", " in", " two", " sentences", "."]
        prompt_ids = []
        for w in prompt_words:
            key = w.replace(" ", "\u0120")
            if key in tok_to_id:
                prompt_ids.append(tok_to_id[key])
        if not prompt_ids:
            prompt_ids = [785, 1128, 374, 279, 6864, 315, 9822, 30]
        print(f"\n=== REAL 40L GENERATION CHECK (prompt_ids={prompt_ids}) ===", flush=True)
        backend.reset()
        for tid in prompt_ids:
            backend.append(tid)
        gen_ids = []
        for _ in range(48):
            logits = backend.logits.detach().cpu().float().numpy().reshape(-1)
            assert np.all(np.isfinite(logits)), "Non-finite logits in 40L generation!"
            nxt = int(np.argmax(logits))
            gen_ids.append(nxt)
            if nxt in eos_ids:
                break
            backend.append(nxt)
        print(f"  Prompt : {decode_tokens(vocab, prompt_ids)!r}", flush=True)
        print(f"  Output : {decode_tokens(vocab, gen_ids)!r}", flush=True)
        print(f"  Gen IDs: {gen_ids[:24]}", flush=True)
        del vocab, tok_to_id
        gc.collect()

        # 2. Full 40L Decode Benchmark (tg32 x 3 trials, plus tg128)
        print("\n=== FULL 40L DECODE BENCHMARK tg32 (3 trials, real weights, single cDSP session) ===", flush=True)
        best_dsp_ms, best_host_ms = 1e9, 1e9
        for tr in range(3):
            backend.reset()
            dsp_us, host_us = [], []
            tok = prompt_ids[0]
            for i in range(32):
                backend.append(tok)
                dsp_us.append(sum(p.dsp_us for p in backend.parts))
                host_us.append(sum(p.host_us for p in backend.parts))
                tok = int(backend.token.item())
            avg_d = float(np.mean(dsp_us)) / 1000.0
            min_d = float(np.min(dsp_us)) / 1000.0
            avg_h = float(np.mean(host_us)) / 1000.0
            best_dsp_ms = min(best_dsp_ms, avg_d)
            best_host_ms = min(best_host_ms, avg_h)
            print(
                f"  trial {tr}: DSP avg={avg_d:6.2f} ms ({1000.0/avg_d:5.2f} tok/s) | "
                f"DSP min={min_d:6.2f} ms ({1000.0/min_d:5.2f} tok/s) | "
                f"Host={avg_h:6.2f} ms ({1000.0/avg_h:5.2f} tok/s)",
                flush=True,
            )

        print("\n=== FULL 40L DECODE BENCHMARK tg128 (matches llama-bench -n 128) ===", flush=True)
        backend.reset()
        dsp_128, host_128 = [], []
        tok = prompt_ids[0]
        for i in range(128):
            backend.append(tok)
            dsp_128.append(sum(p.dsp_us for p in backend.parts))
            host_128.append(sum(p.host_us for p in backend.parts))
            tok = int(backend.token.item())
        avg_d128 = float(np.mean(dsp_128)) / 1000.0
        avg_h128 = float(np.mean(host_128)) / 1000.0
        print(
            f"  tg128: DSP avg={avg_d128:6.2f} ms ({1000.0/avg_d128:5.2f} tok/s) | "
            f"Host={avg_h128:6.2f} ms ({1000.0/avg_h128:5.2f} tok/s)",
            flush=True,
        )

        # 3. Full 40L Prefill Benchmark (pp256, pp512, pp1024, pp4096 — independent runs, head=True on last chunk only)
        print("\n=== FULL 40L PREFILL BENCHMARK (chunk=256, real weights, single cDSP session) ===", flush=True)
        base_toks = [100 + (i * 97) % 10000 for i in range(256)]
        for n_chunks, ctx in [(1, 256), (2, 512), (4, 1024), (16, 4096)]:
            backend.reset()
            td_us, th_us = 0.0, 0.0
            for c in range(n_chunks):
                toks = [(t + c * 31) % 200000 for t in base_toks]
                backend._prefill_chunk(toks, head=(c == n_chunks - 1))
                td_us += sum(p.dsp_us for p in backend.prefill_sets[256])
                th_us += sum(p.host_us for p in backend.prefill_sets[256])
            td, th = td_us / 1000.0, th_us / 1000.0
            print(
                f"  pp{ctx:4d}: DSP TTFT={td:7.1f} ms ({ctx/(td/1000.0):6.1f} tok/s) | "
                f"Host TTFT={th:7.1f} ms ({ctx/(th/1000.0):6.1f} tok/s)",
                flush=True,
            )

        # 4. Full 40L Prefill vs Decode Consistency Check (pp256 vs dec256 on real prompt!)
        print("\n=== FULL 40L PF256 vs DEC256 CONSISTENCY CHECK ===", flush=True)
        chk_toks = [prompt_ids[i % len(prompt_ids)] for i in range(256)]
        backend.reset()
        backend._prefill_chunk(chk_toks, head=True)
        pf_logits = backend.logits.detach().cpu().float().numpy().reshape(-1)
        backend.reset()
        for t in chk_toks:
            backend.append(t)
        dec_logits = backend.logits.detach().cpu().float().numpy().reshape(-1)
        cos = float(np.dot(pf_logits, dec_logits) / (np.linalg.norm(pf_logits) * np.linalg.norm(dec_logits) + 1e-12))
        t_pf, t_dec = int(np.argmax(pf_logits)), int(np.argmax(dec_logits))
        print(
            f"  pf256 vs dec256: fin={bool(np.all(np.isfinite(pf_logits)))} | cos={cos:.6f} | "
            f"top1={'MATCH' if t_pf == t_dec else 'MISMATCH'} ({t_pf} vs {t_dec})",
            flush=True,
        )

        # 5. Full 40L Long-Context Decode (ctx = 4096 & 7936)
        print("\n=== FULL 40L LONG-CONTEXT DECODE (ctx 0, 1024, 4096, 7936) ===", flush=True)
        backend.reset()
        cur_ctx = 0
        for target_ctx in [0, 1024, 4096, 7936]:
            while cur_ctx < target_ctx:
                backend._prefill_chunk(base_toks, head=False)
                cur_ctx += 256
            ds, hs = [], []
            for s in range(16):
                backend.append(prompt_ids[s % len(prompt_ids)])
                cur_ctx += 1
                ds.append(sum(p.dsp_us for p in backend.parts))
                hs.append(sum(p.host_us for p in backend.parts))
            fin = bool(torch.isfinite(backend.logits).all().item())
            print(
                f"  ctx={target_ctx:4d}: DSP avg={np.mean(ds)/1000:6.2f} ms ({1e6/np.mean(ds):5.2f} tok/s) | "
                f"Host={np.mean(hs)/1000:6.2f} ms ({1e6/np.mean(hs):5.2f} tok/s) | fin={fin}",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compile":
        compile_all()
    elif mode == "bench":
        run_bench()
    else:
        raise SystemExit(f"Unknown mode {mode!r}; use 'compile' or 'bench'.")
