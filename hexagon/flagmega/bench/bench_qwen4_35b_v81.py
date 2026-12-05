"""Full 40-Layer Qwen4-35B-A3B (Q4_K_M, qwen4exp, 34.74 GiB GGUF) on Qualcomm Hexagon v81.

Architecture (40 trunk layers, 30 GDN-sigmoid + 10 QSA FullAttn, HC=4, Layer-1 Q5_0 PLE, 256 experts top-8):
  - PLE table (`per_layer_token_embd.weight`, 13.11 GiB Q5_0): lazy host-side byte-range lookup (<0.05 ms/tok).
  - Token embedding (`token_embd.weight`, 0.503 GiB Q8_0): lazy host-side lookup (`host_embedding=True`, <0.02 ms/tok).
  - Trunk + Output Head (20.65 GiB across 18 pipelined parts `p00..p17`, max part <=1.50 GiB, in ONE shared `libqwen4_35b.so` + 1 cDSP session):
      p00..p13 (blk.0..36, 37 layers) : 18.42 GiB permanently pinned in MCDM dmabuf
      p14      (blk.37)               :  0.47 GiB (pinned or overflow via --overflow)
      p15      (blk.38)               :  0.47 GiB (shared 0.78 GiB overflow slot)
      p16      (blk.39, Q6K/Q80/Q80)  :  0.78 GiB (shared 0.78 GiB overflow slot)
      p17      (output_hc + lm_head)  :  0.51 GiB (shared 0.78 GiB overflow slot)
    Total MCDM pinned dmabuf:
      - default --overflow 14,15,16,17 : ~19.36 GiB (~550 MiB headroom below 19.914 GiB Windows MCDM cap!)
      - tight   --overflow 15,16,17    : ~19.82 GiB (38/40 layers pinned, only 1.76 GiB staged/tok)
      - full    --overflow none        : ~20.80 GiB (for 64 GB / Linux / Android devices)

Modes:
  compile (x64 venv):   renders all 36 programs (18 dec + 18 pf128) and links libqwen4_35b.so.
  bench   (ARM64 venv): signs library, runs real text generation, tg32/tg128, pp128..pp2048, and pf256 vs dec256.
  verify  (ARM64 venv): process-isolated cross-engine verification vs independent llama.cpp pure CPU.
"""
from __future__ import annotations

import gc
import json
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
from bench_35b_40l_e2e import load_vocab, decode_tokens

OUT = Path(r"C:\Users\hj\fm-v81")
GGUF_PATH = OUT / "models" / "Qwen4-35B-A3B-Q4_K_M.gguf"
WORK = OUT / "art_qwen4_35b"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SO_NAME = "libqwen4_35b.so"
NUM_BLOCKS = 8     # 8 * 256 = 2048 context (exact QSA full attention since indexer_top_k=2048)
PF_CHUNK = 128     # 128-token native prefill chunk (fp16-softmax, valid-rows/v1 padded tail)

PART_SPLITS = [
    ("p00", (0, 1), "prefix"),         # 1.22 GiB (incl. Layer-1 PLE, host_embedding=True)
    ("p01", (2, 3), "middle"),         # 1.18 GiB
    ("p02", (4, 5), "middle"),         # 1.07 GiB (split <=1.50 GiB for pf128 cDSP VA headroom)
    ("p03", (6, 7), "middle"),         # 1.12 GiB
    ("p04", (8, 9), "middle"),         # 1.12 GiB
    ("p05", (10, 11, 12), "middle"),   # 1.41 GiB
    ("p06", (13, 14, 15), "middle"),   # 1.41 GiB
    ("p07", (16, 17, 18), "middle"),   # 1.41 GiB
    ("p08", (19, 20, 21), "middle"),   # 1.41 GiB
    ("p09", (22, 23, 24), "middle"),   # 1.41 GiB
    ("p10", (25, 26, 27), "middle"),   # 1.41 GiB
    ("p11", (28, 29, 30), "middle"),   # 1.41 GiB
    ("p12", (31, 32, 33), "middle"),   # 1.47 GiB
    ("p13", (34, 35, 36), "middle"),   # 1.47 GiB
    ("p14", (37,), "middle"),          # 0.47 GiB
    ("p15", (38,), "middle"),          # 0.47 GiB
    ("p16", (39,), "middle"),          # 0.78 GiB (FullAttn + Q6_K/Q8_0/Q8_0)
    ("p17", (), "suffix"),             # 0.51 GiB (BF16 output_hc + Q8_0 lm_head)
]


def _parse_overflow() -> tuple[int, ...]:
    for i, arg in enumerate(sys.argv):
        if arg == "--overflow" and i + 1 < len(sys.argv):
            val = sys.argv[i + 1].strip().lower()
            if val in ("none", "", "off"):
                return ()
            return tuple(int(x) for x in val.split(",") if x.strip())
    return (14, 15, 16, 17)


def compile_all():
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen4_exp import Qwen4ExpImporter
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
    os.environ.setdefault("HEXAGON_SDK_ROOT", r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
    os.environ.setdefault("HEXAGON_TOOLS_ROOT", r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools")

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
            imp = Qwen4ExpImporter(
                ckpt,
                layers=layers,
                block_size=256,
                num_blocks=NUM_BLOCKS,
                numerics=numerics,
                part=part,
                execution_phase=phase,
                num_tokens=ntok,
                last_logits=last_logits,
                host_embedding=(part == "prefix"),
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
            print(f"Rendered {name:12s} (M={ntok:3d}, nb={NUM_BLOCKS}, layers={layers}) in {time.perf_counter()-t0:.1f}s", flush=True)
        else:
            print(f"Reusing  {name:12s}", flush=True)
        sources.append(src_path)

    # Verify decode & prefill share 100% bit-identical rdata on every part before linking!
    tot_rdata = 0
    for pname, _, _ in PART_SPLITS:
        md = json.loads((WORK / f"dec_{pname}" / "artifact.json").read_text())["rdata"]
        mp = json.loads((WORK / f"pf{PF_CHUNK}_{pname}" / "artifact.json").read_text())["rdata"]
        tot_rdata += int(md["nbytes"])
        if md["sha256"] != mp["sha256"] or md["nbytes"] != mp["nbytes"]:
            raise RuntimeError(f"rdata mismatch on {pname}: dec={md['nbytes']} ({md['sha256'][:12]}) vs pf={mp['nbytes']} ({mp['sha256'][:12]})")
    print(f"Verified 100% bit-identical decode/prefill rdata across all {len(PART_SPLITS)} parts (total {tot_rdata/1073741824:.3f} GiB)", flush=True)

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

    overflow = _parse_overflow()
    so_path = WORK / SO_NAME
    stg = OUT / "stage_qwen4_35b"
    package_and_sign(stg, [SKEL, so_path], cat_name="fmqwen4.cat")
    _setup_env(stg)

    n_parts = len(PART_SPLITS)
    dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
    pf_dirs = [WORK / f"pf{PF_CHUNK}_{pname}" for pname, _, _ in PART_SPLITS] if include_prefill else ()

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(str(stg / SO_NAME), list(range(n_parts)))],
        overflow_parts=overflow,
    )
    try:
        info = backend.info()
        tot_rdata_gib = sum(p["rdata_bytes"] for p in info["parts"]) / 1073741824
        print(
            f"\n=== FULL 40L Qwen4-35B-A3B (Q4_K_M, {tot_rdata_gib:.3f} GiB trunk rdata, overflow={overflow}) ON HEXAGON v81 | "
            f"cap={info['capacity']} | pad={backend.prefill_padding} | load={info['load_ms']/1000:.1f}s | prepare={backend.prepare_ms/1000:.1f}s ===",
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
                t_wall0 = time.perf_counter()
                for _ in range(n_tok):
                    backend.append(tok)
                    dsp_us.append(sum(p.dsp_us for p in backend.parts))
                    host_us.append(sum(p.host_us for p in backend.parts))
                    tok = int(backend.token.item())
                wall_ms = (time.perf_counter() - t_wall0) * 1000.0 / n_tok
                d_ms = float(np.mean(dsp_us)) / 1000.0
                h_ms = float(np.mean(host_us)) / 1000.0
                min_ms = float(np.min(dsp_us)) / 1000.0
                best_d, best_h = min(best_d, d_ms), min(best_h, wall_ms)
                print(
                    f"  [Decode tg{n_tok:3d} tr{tr}] DSP avg={d_ms:6.2f} ms ({1000/d_ms:6.2f} tok/s, min {min_ms:.2f}ms) | "
                    f"HostRPC={h_ms:6.2f} ms | Wall={wall_ms:6.2f} ms ({1000/wall_ms:6.2f} tok/s) | fin={bool(torch.isfinite(backend.logits).all())}",
                    flush=True,
                )
                if n_tok == 32 and tr == 0:
                    parts_str = " ".join(f"p{i:02d}={p.dsp_us/1000:.2f}" for i, p in enumerate(backend.parts))
                    print(f"    [Per-Part Decode DSP ms] {parts_str}", flush=True)
            if trials > 1:
                print(f"  [Decode tg{n_tok:3d} BEST] DSP={1000/best_d:.2f} tok/s | Wall={1000/best_h:.2f} tok/s", flush=True)

        # 3. Native Prefill pp128 / pp256 / pp512 / pp1024 / pp2048
        if include_prefill:
            base_toks = [100 + (i * 97) % 10000 for i in range(PF_CHUNK)]
            for pp in (128, 256, 512, 1024, 2048):
                n_chunks = pp // PF_CHUNK
                d_runs, w_runs = [], []
                for _ in range(3 if pp <= 1024 else 1):
                    backend.reset()
                    td_us = 0.0
                    t_w0 = time.perf_counter()
                    for c in range(n_chunks):
                        toks = [(t + c * 31) % 200000 for t in base_toks]
                        backend.history = [(t + j * 31) % 200000 for j in range(c) for t in base_toks]
                        backend._prefill_chunk(toks, head=(c == n_chunks - 1))
                        td_us += sum(p.dsp_us for p in backend.prefill_sets[PF_CHUNK])
                    w_runs.append((time.perf_counter() - t_w0) * 1000.0)
                    d_runs.append(td_us / 1000.0)
                lg = backend.logits.detach().cpu().float().numpy().reshape(-1)
                print(
                    f"  [Native pp{pp:4d}] DSP TTFT avg={np.mean(d_runs):7.1f} ms ({pp/(np.mean(d_runs)/1000):6.1f} tok/s) | "
                    f"Wall TTFT avg={np.mean(w_runs):7.1f} ms ({pp/(np.mean(w_runs)/1000):6.1f} tok/s) | fin={bool(np.isfinite(lg).all())} top1={int(np.argmax(lg))}",
                    flush=True,
                )
                if pp == 128:
                    pf_str = " ".join(f"p{i:02d}={p.dsp_us/1000:.1f}" for i, p in enumerate(backend.prefill_sets[PF_CHUNK]))
                    print(f"    [Per-Part pp128 DSP ms] {pf_str}", flush=True)

            # 4. Self-consistency: pf256 (2x128) vs dec256
            chk_toks = [prompt_ids[i % len(prompt_ids)] for i in range(256)]
            backend.reset()
            backend.prefill(chk_toks)
            pf_lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            backend.reset()
            for t in chk_toks:
                backend.append(t)
            dec_lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            cos = float(np.dot(pf_lg, dec_lg) / (np.linalg.norm(pf_lg) * np.linalg.norm(dec_lg) + 1e-12))
            print(
                f"  [Self-Check pf256 vs dec256] cos={cos:.6f} | top1={'MATCH' if int(np.argmax(pf_lg))==int(np.argmax(dec_lg)) else 'DIFF'} ({int(np.argmax(pf_lg))} vs {int(np.argmax(dec_lg))})",
                flush=True,
            )
    finally:
        backend.close()


def verify_cpu():
    """Process-isolated cross-engine verification vs independent llama.cpp pure CPU."""
    from verify_cross_engine_v81 import run_llama_cpu_reference, compare_logits, compute_ppl
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    npz = OUT / "tmp_qwen4_35b_cpu_ref.npz"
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
        overflow = _parse_overflow()
        with np.load(npz) as d:
            toks_eval = d["toks_eval"].tolist()
            toks_pf256 = d["toks_pf256"].tolist()
            cpu_ppl = float(d["ref_ppl"][0])
            vlen = int(d["vocab_size"][0])

        so_path = WORK / SO_NAME
        stg = OUT / "stage_qwen4_35b"
        package_and_sign(stg, [SKEL, so_path], cat_name="fmqwen4.cat")
        _setup_env(stg)

        dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
        pf_dirs = [WORK / f"pf{PF_CHUNK}_{pname}" for pname, _, _ in PART_SPLITS]
        be = HexagonPipelineBackend(
            dec_dirs, prefill=pf_dirs,
            session_groups=[(str(stg / SO_NAME), list(range(len(PART_SPLITS))))],
            overflow_parts=overflow,
        )
        try:
            be.reset()
            v81_dec = []
            for tid in toks_eval:
                be.append(tid)
                v81_dec.append(be.logits.detach().cpu().float().numpy().reshape(-1)[:vlen].copy())
            be.reset()
            be.prefill(toks_pf256)
            lg_pf = be.logits.detach().cpu().float().numpy().reshape(-1)[:vlen].copy()
        finally:
            be.close()

        with np.load(npz) as d:
            ref_dec = d["ref_dec"]
            ref_pf256 = d["ref_pf256"]
            ms = [compare_logits(ref_dec[t], v81_dec[t]) for t in range(len(toks_eval))]
            v81_ppl = compute_ppl(v81_dec, toks_eval)
            print(
                f"  [Qwen4-35B-A3B Decode ({len(toks_eval)} tok, crossing kv_len=128) vs llama.cpp CPU] "
                f"cos avg={np.mean([x['cos'] for x in ms]):.6f} (min={np.min([x['cos'] for x in ms]):.6f}, t127={ms[127]['cos']:.6f}) | "
                f"KL avg={np.mean([x['kl'] for x in ms]):.5f} | Top1={np.mean([x['top1_match'] for x in ms])*100:.1f}% | Top5={np.mean([x['top5_overlap'] for x in ms])*100:.1f}% | "
                f"PPL: v81={v81_ppl:.4f} vs CPU={cpu_ppl:.4f} (dPPL={abs(v81_ppl-cpu_ppl)/cpu_ppl*100:.3f}%)",
                flush=True,
            )
            mp = compare_logits(ref_pf256, lg_pf)
            print(
                f"  [Qwen4-35B-A3B Native pf256 (2x128) vs llama.cpp CPU] "
                f"cos={mp['cos']:.6f} | KL={mp['kl']:.5f} | top1={mp['top1_got']} vs {mp['top1_ref']} ({'MATCH' if mp['top1_match'] else 'DIFF'}) | top5={mp['top5_overlap']*100:.0f}%",
                flush=True,
            )
        return

    extra = [a for a in sys.argv[2:] if a not in ("--cpu", "--v81")]
    subprocess.run([sys.executable, __file__, "verify", "--cpu"], check=True)
    subprocess.run([sys.executable, __file__, "verify", "--v81", *extra], check=True)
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
