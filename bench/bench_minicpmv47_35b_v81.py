"""Full 40-Layer MiniCPM-V-4_7-35B-A3B (Q4_K_M, 19.71 GiB, qwen35moe) on Qualcomm Hexagon v81.

14 pipelined parts covering all 40 layers (30 GDN + 10 Full Attn, 256 experts top-8, vocab=248,144)
in ONE shared DSP library `libminicpmv47_35b.so` + ONE single cDSP session (DELAYED_MMAP=1).

Memory budget on 32 GB Windows MCDM (~19.914 GiB pinned dmabuf ceiling):
  - 14-part rdata weights: 19.703 GiB (reused via rdata_cache)
  - NUM_BLOCKS=8 (2048 ctx KV cache): 41.9 MB (saves 125.8 MB vs 8K)
  - PF_CHUNK=128 (fp16-softmax): 38.4 MB shared scratch + 15 MB IO (saves 53.1 MB vs pf256)
  - Total pinned dmabuf: ~19.85 GiB (cleanly inside 19.914 GiB ceiling with ~60 MB headroom!)

Modes:
  compile (x64 venv):   renders all 28 programs (14 dec + 14 pf128) and links libminicpmv47_35b.so.
  bench   (ARM64 venv): signs library, benchmarks tg32/tg128 Decode, pp128/pp256/pp512/pp1024 Prefill,
                        real fluent text generation, and pf256 vs dec256 self-consistency.
  verify  (ARM64 venv): process-isolated cross-engine verification vs independent llama.cpp pure CPU.
"""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from bench_35b_40l_e2e import PART_SPLITS, load_vocab, decode_tokens

OUT = Path(r"C:\Users\hj\fm-v81")
GGUF_PATH = OUT / "models" / "MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf"
WORK = OUT / "art_minicpmv47_35b"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SO_NAME = "libminicpmv47_35b.so"
NUM_BLOCKS = 8    # 8 * 256 = 2048 context (fits 19.703 GiB weights inside 19.914 GiB MCDM dmabuf cap)
PF_CHUNK = 128    # 128-token native prefill chunk (fp16-softmax with fixed 0x090c hvx_exp2_f16)


def compile_all():
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    if not GGUF_PATH.is_file():
        raise FileNotFoundError(f"Missing GGUF: {GGUF_PATH}")

    def _stub_build_cpp_package(source, output, **kwargs):
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x7fELF")
        return out_p
    cpp_pkg.build_cpp_package = _stub_build_cpp_package

    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    WORK.mkdir(parents=True, exist_ok=True)
    rdata_cache = WORK / "rdata_cache"
    rdata_cache.mkdir(parents=True, exist_ok=True)
    ckpt = GGUFCheckpoint(GGUF_PATH)
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")

    specs = []
    for pname, layers, part in PART_SPLITS:
        specs.append((f"dec_{pname}", layers, part, "decode", 1, False, "hexagon-v73-decode"))
    for pname, layers, part in PART_SPLITS:
        specs.append((f"pf{PF_CHUNK}_{pname}", layers, part, "prefill", PF_CHUNK, part == "suffix", "hexagon-v73-prefill-fp16-softmax"))

    force_rebuild = "--force" in sys.argv
    sources = []
    t_all = time.perf_counter()
    for name, layers, part, phase, ntok, last_logits, numerics in specs:
        art_dir = WORK / name
        src_path = art_dir / "generated_kernels.cpp"
        if force_rebuild and art_dir.exists():
            shutil.rmtree(art_dir)
        if not src_path.is_file() or not (art_dir / "artifact.json").is_file():
            t0 = time.perf_counter()
            imp = Qwen35DenseImporter(
                ckpt,
                layers=layers,
                block_size=256,
                num_blocks=NUM_BLOCKS,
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
            print(f"Rendered {name:12s} (M={ntok}, nb={NUM_BLOCKS}, layers={layers}) in {time.perf_counter()-t0:.1f}s", flush=True)
        else:
            print(f"Reusing  {name:12s}", flush=True)
        sources.append(src_path)

    so_path = WORK / SO_NAME
    tl = time.perf_counter()
    build_hexagon_program_library(sources, so_path)
    print(
        f"Linked {SO_NAME} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} programs) "
        f"in {time.perf_counter()-tl:.1f}s | total {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def _setup_env(stg: Path):
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(SDK_MCDM)
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "1"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"


def bench_all(include_prefill: bool = True):
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    so_path = WORK / SO_NAME
    stg = OUT / "stage_minicpmv47_35b"
    package_and_sign(stg, [SKEL, so_path], cat_name="fmmcpv47.cat")
    _setup_env(stg)

    n_parts = len(PART_SPLITS)
    dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
    pf_dirs = [WORK / f"pf{PF_CHUNK}_{pname}" for pname, _, _ in PART_SPLITS] if include_prefill else ()

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(str(stg / SO_NAME), list(range(n_parts)))],
    )
    try:
        info = backend.info()
        tot_rdata_gb = sum(p["rdata_bytes"] for p in info["parts"]) / 1e9
        print(
            f"\n=== FULL 40L MiniCPM-V-4_7-35B-A3B (Q4_K_M, {tot_rdata_gb:.2f} GB rdata) ON HEXAGON v81 | "
            f"cap={info['capacity']} | load={info['load_ms']/1000:.1f}s | prepare={backend.prepare_ms/1000:.1f}s ===",
            flush=True,
        )

        # 1. Real Text Generation Sanity Check
        vocab, eos_ids = load_vocab(GGUF_PATH)
        tok_to_id = {t: i for i, t in enumerate(vocab)}
        prompt_words = ["Explain", " what", " a", " Qualcomm", " Hexagon", " DSP", " is", " in", " two", " sentences", "."]
        prompt_ids = [tok_to_id[w.replace(" ", "\u0120")] for w in prompt_words if w.replace(" ", "\u0120") in tok_to_id]
        if not prompt_ids:
            prompt_ids = [785, 1128, 374, 279, 6864, 315, 9822, 30]
        backend.reset()
        for tid in prompt_ids:
            backend.append(tid)
        gen_ids = []
        for _ in range(48):
            lg = backend.logits.detach().cpu().float().numpy().reshape(-1)
            assert np.all(np.isfinite(lg)), "Non-finite logits!"
            nxt = int(np.argmax(lg))
            gen_ids.append(nxt)
            if nxt in eos_ids:
                break
            backend.append(nxt)
        print(f"  Prompt : {decode_tokens(vocab, prompt_ids)!r}", flush=True)
        print(f"  Output : {decode_tokens(vocab, gen_ids)!r}", flush=True)
        del vocab, tok_to_id
        gc.collect()

        # 2. Decode tg32 (3 trials) & tg128
        for n_tok, trials in ((32, 3), (128, 1)):
            best_d, best_h = 1e9, 1e9
            for tr in range(trials):
                backend.reset()
                tok = prompt_ids[0]
                dsp_us, host_us = [], []
                for _ in range(n_tok):
                    backend.append(tok)
                    dsp_us.append(sum(p.dsp_us for p in backend.parts))
                    host_us.append(sum(p.host_us for p in backend.parts))
                    tok = int(backend.token.item())
                d_ms = float(np.mean(dsp_us)) / 1000.0
                h_ms = float(np.mean(host_us)) / 1000.0
                min_ms = float(np.min(dsp_us)) / 1000.0
                best_d, best_h = min(best_d, d_ms), min(best_h, h_ms)
                print(
                    f"  [Decode tg{n_tok:3d} tr{tr}] DSP avg={d_ms:6.2f} ms ({1000/d_ms:6.2f} tok/s, min {min_ms:.2f}ms / {1000/min_ms:.2f}) | "
                    f"Host avg={h_ms:6.2f} ms ({1000/h_ms:6.2f} tok/s) | fin={bool(torch.isfinite(backend.logits).all())}",
                    flush=True,
                )
            if trials > 1:
                print(f"  [Decode tg{n_tok:3d} BEST] DSP={1000/best_d:.2f} tok/s | Host={1000/best_h:.2f} tok/s", flush=True)

        # 3. Native Prefill pp128 / pp256 / pp512 / pp1024
        if include_prefill:
            base_toks = [100 + (i * 97) % 10000 for i in range(PF_CHUNK)]
            for pp in (128, 256, 512, 1024):
                n_chunks = pp // PF_CHUNK
                d_runs, h_runs = [], []
                for _ in range(3):
                    backend.reset()
                    td_us = th_us = 0.0
                    for c in range(n_chunks):
                        toks = [(t + c * 31) % 200000 for t in base_toks]
                        backend._prefill_chunk(toks, head=(c == n_chunks - 1))
                        td_us += sum(p.dsp_us for p in backend.prefill_sets[PF_CHUNK])
                        th_us += sum(p.host_us for p in backend.prefill_sets[PF_CHUNK])
                    d_runs.append(td_us / 1000.0)
                    h_runs.append(th_us / 1000.0)
                lg = backend.logits.detach().cpu().float().numpy().reshape(-1)
                print(
                    f"  [Native pp{pp:4d}] DSP TTFT avg={np.mean(d_runs):7.1f} ms ({pp/(np.mean(d_runs)/1000):6.1f} tok/s, min {np.min(d_runs):.1f}ms) | "
                    f"Host TTFT avg={np.mean(h_runs):7.1f} ms ({pp/(np.mean(h_runs)/1000):6.1f} tok/s) | fin={bool(np.isfinite(lg).all())} top1={int(np.argmax(lg))}",
                    flush=True,
                )

            # 4. Self-consistency: pf256 (2x128) vs dec256
            chk_toks = [prompt_ids[i % len(prompt_ids)] for i in range(256)]
            backend.reset()
            backend._prefill_chunk(chk_toks[:128], head=False)
            backend._prefill_chunk(chk_toks[128:], head=True)
            pf_lg = backend.logits.detach().cpu().float().numpy().reshape(-1)
            backend.reset()
            for t in chk_toks:
                backend.append(t)
            dec_lg = backend.logits.detach().cpu().float().numpy().reshape(-1)
            cos = float(np.dot(pf_lg, dec_lg) / (np.linalg.norm(pf_lg) * np.linalg.norm(dec_lg) + 1e-12))
            print(
                f"  [Self-Check pf256 vs dec256] cos={cos:.6f} | top1={'MATCH' if int(np.argmax(pf_lg))==int(np.argmax(dec_lg)) else 'DIFF'} ({int(np.argmax(pf_lg))} vs {int(np.argmax(dec_lg))})",
                flush=True,
            )
    finally:
        backend.close()


def verify_cpu():
    """Process-isolated cross-engine check vs independent llama.cpp pure CPU."""
    from verify_cross_engine_v81 import run_llama_cpu_reference, compare_logits, compute_ppl
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    npz = OUT / "tmp_minicpmv47_cpu_ref.npz"
    if len(sys.argv) >= 3 and sys.argv[2] == "--cpu":
        ref = run_llama_cpu_reference(GGUF_PATH, n_eval=140, need_pf256=True)
        np.savez(
            npz,
            toks_eval=np.array(ref["toks_eval"], dtype=np.int32),
            toks_pf256=np.array(ref["toks_pf256"], dtype=np.int32),
            ref_dec=np.stack(ref["ref_dec"], axis=0),
            ref_pf256=ref["ref_pf256"],
            ref_ppl=np.array([ref["ref_ppl"]], dtype=np.float64),
            vocab_size=np.array([ref["vocab_size"]], dtype=np.int32),
        )
        return
    if len(sys.argv) >= 3 and sys.argv[2] == "--v81":
        # Load only tiny token arrays before opening 19.85 GiB cDSP session (keeps 139 MB ref_dec off RAM!)
        with np.load(npz) as d:
            toks_eval = d["toks_eval"].tolist()
            toks_pf256 = d["toks_pf256"].tolist()
            cpu_ppl = float(d["ref_ppl"][0])
            vlen = int(d["vocab_size"][0])

        so_path = WORK / SO_NAME
        stg = OUT / "stage_minicpmv47_35b"
        package_and_sign(stg, [SKEL, so_path], cat_name="fmmcpv47.cat")
        _setup_env(stg)

        dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
        pf_dirs = [WORK / f"pf{PF_CHUNK}_{pname}" for pname, _, _ in PART_SPLITS]
        be = HexagonPipelineBackend(
            dec_dirs, prefill=pf_dirs,
            session_groups=[(str(stg / SO_NAME), list(range(len(PART_SPLITS))))],
        )
        try:
            be.reset()
            v81_dec = []
            for tid in toks_eval:
                be.append(tid)
                v81_dec.append(be.logits.detach().cpu().float().numpy().reshape(-1)[:vlen].copy())
            be.reset()
            for off in range(0, len(toks_pf256), PF_CHUNK):
                be._prefill_chunk(toks_pf256[off:off + PF_CHUNK], head=(off + PF_CHUNK >= len(toks_pf256)))
            lg_pf = be.logits.detach().cpu().float().numpy().reshape(-1)[:vlen].copy()
        finally:
            be.close()

        # Compare after closing cDSP session (plenty of RAM)
        with np.load(npz) as d:
            ref_dec = d["ref_dec"]
            ref_pf256 = d["ref_pf256"]
            ms = [compare_logits(ref_dec[t], v81_dec[t]) for t in range(len(toks_eval))]
            v81_ppl = compute_ppl(v81_dec, toks_eval)
            print(
                f"  [MiniCPM-V-4.7 Decode ({len(toks_eval)} tok, crossing kv_len=128) vs llama.cpp CPU] "
                f"cos avg={np.mean([x['cos'] for x in ms]):.6f} (min={np.min([x['cos'] for x in ms]):.6f}, t127={ms[127]['cos']:.6f}) | "
                f"KL avg={np.mean([x['kl'] for x in ms]):.5f} | Top1={np.mean([x['top1_match'] for x in ms])*100:.1f}% | Top5={np.mean([x['top5_overlap'] for x in ms])*100:.1f}% | "
                f"PPL: v81={v81_ppl:.4f} vs CPU={cpu_ppl:.4f} (dPPL={abs(v81_ppl-cpu_ppl)/cpu_ppl*100:.3f}%)",
                flush=True,
            )
            mp = compare_logits(ref_pf256, lg_pf)
            print(
                f"  [MiniCPM-V-4.7 Native pf256 (2x128) vs llama.cpp CPU] "
                f"cos={mp['cos']:.6f} | KL={mp['kl']:.5f} | top1={mp['top1_got']} vs {mp['top1_ref']} ({'MATCH' if mp['top1_match'] else 'DIFF'}) | top5={mp['top5_overlap']*100:.0f}%",
                flush=True,
            )
        return

    subprocess.run([sys.executable, __file__, "verify", "--cpu"], check=True)
    subprocess.run([sys.executable, __file__, "verify", "--v81"], check=True)
    if npz.exists():
        npz.unlink()


if __name__ == "__main__":
    act = sys.argv[1] if len(sys.argv) > 1 else "bench"
    if act == "compile":
        compile_all()
    elif act == "bench":
        bench_all(include_prefill=True)
    elif act == "bench-dec":
        bench_all(include_prefill=False)
    elif act == "verify":
        verify_cpu()
    else:
        raise SystemExit(f"Unknown action {act!r}")
