"""Full 40-Layer Qwen3.6-35B-A3B (UD-Q4_K_S, 20.89 GB) Multi-Token Verify (M=4 & M=8 FP16-HMX)
Sharing ONE rdata_cache + ONE cDSP session (DELAYED_MMAP=1) with M=1 Decode!

Modes:
  build (x64 Prism venv): reuses art_35b_40l/dec_p0..13 & rdata_cache, renders ver4_p0..13 & ver8_p0..13
                          with FP16-HMX dense projections + FP16-HMX Q6_K lm_head, links lib35b_40l_mtp.so.
  bench (ARM64 venv):     signs lib35b_40l_mtp.so, verifies M=4/M=8 accuracy vs step-by-step M=1 (cos & top-1),
                          and benchmarks full 40L M=1, M=4, M=8 verify throughput on Hexagon v81!
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from bench_35b_40l_e2e import PART_SPLITS, GGUF_PATH

OUT = Path(r"C:\Users\hj\fm-v81")
WORK = OUT / "art_35b_40l"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SO_NAME = "lib35b_40l_mtp.so"


def build_35b_mtp():
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.numerics.dense_decode import HEXAGON_V73_PREFILL
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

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
    verify_num = replace(HEXAGON_V73_PREFILL, name="hexagon-v73-verify", head_activation_quantization="fp16_hmx")

    specs = []
    for pname, layers, part in PART_SPLITS:
        specs.append((f"dec_{pname}", layers, part, "decode", 1, False, "hexagon-v73-decode"))
    for pname, layers, part in PART_SPLITS:
        specs.append((f"ver4_{pname}", layers, part, "prefill", 4, False, verify_num))
    for pname, layers, part in PART_SPLITS:
        specs.append((f"ver8_{pname}", layers, part, "prefill", 8, False, verify_num))

    sources = []
    t_all = time.perf_counter()
    for name, layers, part, phase, ntok, last_logits, numerics in specs:
        art_dir = WORK / name
        src_path = art_dir / "generated_kernels.cpp"
        if not src_path.is_file() or not (art_dir / "artifact.json").is_file():
            if art_dir.exists():
                shutil.rmtree(art_dir)
            t0 = time.perf_counter()
            imp = Qwen35DenseImporter(
                ckpt,
                layers=layers,
                block_size=256,
                num_blocks=32,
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
            print(f"Rendered {name:10s} (M={ntok}, layers={layers}) in {time.perf_counter()-t0:.1f}s", flush=True)
        else:
            print(f"Reusing  {name:10s}", flush=True)
        sources.append(src_path)

    so_path = WORK / SO_NAME
    tl = time.perf_counter()
    build_hexagon_program_library(sources, so_path)
    print(
        f"Linked {SO_NAME} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} programs) "
        f"in {time.perf_counter()-tl:.1f}s | total {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def bench_35b_mtp():
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    so_path = WORK / SO_NAME
    stg = OUT / "stage_35b_40l_mtp"
    package_and_sign(stg, [SKEL, so_path], cat_name="fm35bmtp.cat")

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "1"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    n_parts = len(PART_SPLITS)
    dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
    ver4_dirs = [WORK / f"ver4_{pname}" for pname, _, _ in PART_SPLITS]
    ver8_dirs = [WORK / f"ver8_{pname}" for pname, _, _ in PART_SPLITS]

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=(ver4_dirs, ver8_dirs),
        session_groups=[(str(stg / SO_NAME), list(range(n_parts)))],
    )
    try:
        info = backend.info()
        print(
            f"\n=== FULL 40L Qwen3.6-35B-A3B MULTI-TOKEN VERIFY SOTA | "
            f"load={info['load_ms']/1000:.1f}s | prepare={backend.prepare_ms/1000:.1f}s | "
            f"shared 20.89 GB rdata (dec1 + ver4 + ver8) ===",
            flush=True,
        )
        chain_by_m = dict(backend.prefill_sets)

        def run_chain(ch, toks_list, read_logits: bool = True, flags: int = 0):
            t_in = torch.tensor(toks_list, dtype=torch.int32)
            ch[0].views[ch[0].first_name].copy_(t_in.reshape(ch[0].views[ch[0].first_name].shape))
            segs = [(p.arguments, p.program | (flags << 16)) for p in ch]
            status, dsp_us, host_us = ch[0].session.launch_chain(segs)
            if status:
                raise RuntimeError(f"launch_chain failed: {status}")
            last_p = ch[-1]
            if not read_logits:
                return last_p.views[last_p.results[1]].detach().cpu().numpy().reshape(-1).tolist(), dsp_us, host_us
            return last_p.views[last_p.results[0]].detach().cpu().float().numpy().copy(), dsp_us, host_us

        def commit_gdn_spec(ch, accepted: int):
            flags = 0x8000 | ((int(accepted) & 0x3ff) << 4)
            segs = [(p.arguments, p.program | (flags << 16)) for p in ch]
            status, dsp_us, host_us = ch[0].session.launch_chain(segs)
            if status:
                raise RuntimeError(f"35B GDN spec commit(accepted={accepted}) failed: {status}")
            return dsp_us, host_us

        def set_kv_len(new_len: int):
            for p in backend.parts:
                buffers = {name: buf for (buf, _), name in zip(p.arguments, p._signature)}
                for name, val in [
                    ("paged_state_2", np.array([new_len], dtype=np.int32)),
                    ("paged_state_3", np.array([new_len], dtype=np.int64)),
                ]:
                    if name in buffers:
                        buf = buffers[name]
                        p.views[name].numpy()[:] = val
                        if not p.session.sync_range(buf, 0, buf.nbytes, to_host=False):
                            p.session.set_host_access(buf, True)
                            p.views[name].numpy()[:] = val
                            p.session.set_host_access(buf, False)
            backend.length = new_len

        def set_logits_host_access(ch, enabled: bool):
            last_p = ch[-1]
            logits_name = last_p.results[0]
            for (buf, _), name in zip(last_p.arguments, last_p._signature):
                if name == logits_name:
                    last_p.session.set_host_access(buf, enabled)
                    break

        # 1. Exact Accuracy Verification: M=4 & M=8 vs step-by-step M=1 on real 40L weights!
        test_toks = [785, 29382, 34475, 429, 264, 11136, 429, 1084]
        backend.reset()
        ref_logits, ref_top1 = [], []
        for tid in test_toks:
            backend.append(tid)
            lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            ref_logits.append(lg)
            ref_top1.append(int(np.argmax(lg)))

        for M in (4, 8):
            backend.reset()
            lg_m, d_us, h_us = run_chain(chain_by_m[M], test_toks[:M], read_logits=True)
            lg_m = lg_m.reshape(M, -1)
            cos_list, matches = [], 0
            for i in range(M):
                c = float(np.dot(lg_m[i], ref_logits[i]) / (np.linalg.norm(lg_m[i]) * np.linalg.norm(ref_logits[i]) + 1e-12))
                cos_list.append(c)
                if int(np.argmax(lg_m[i])) == ref_top1[i]:
                    matches += 1
            print(
                f"  [Accuracy 40L M={M} vs M=1] cos min={min(cos_list):.6f}, avg={np.mean(cos_list):.6f} | "
                f"top-1 match = {matches}/{M} | finite={bool(np.isfinite(lg_m).all())}",
                flush=True,
            )

        # 2. Warmup + Full 40L Throughput (M=1 vs M=4 vs M=8, zero-copy next_token!)
        for M in (4, 8):
            set_logits_host_access(chain_by_m[M], False)
            backend.reset()
            run_chain(chain_by_m[M], test_toks[:M], read_logits=False)
        backend.reset()
        for _ in range(4):
            backend.append(785)

        backend.reset()
        d1, h1 = [], []
        tok = 785
        for _ in range(32):
            backend.append(tok)
            d1.append(sum(p.dsp_us for p in backend.parts))
            h1.append(sum(p.host_us for p in backend.parts))
            tok = int(backend.token.item())
        d1_ms = float(np.mean(d1)) / 1000.0
        h1_ms = float(np.mean(h1)) / 1000.0
        print(
            f"  [Throughput 40L M=1 (32 calls = 32 tok)] DSP {d1_ms:6.2f} ms/call ({1000/d1_ms:6.2f} tok/s) | "
            f"Host {h1_ms:6.2f} ms/call ({1000/h1_ms:6.2f} tok/s)",
            flush=True,
        )

        for M in (4, 8):
            backend.reset()
            dm, hm = [], []
            n_calls = 32 // M
            for _ in range(n_calls):
                _, d_us, h_us = run_chain(chain_by_m[M], test_toks[:M], read_logits=False)
                dm.append(d_us)
                hm.append(h_us)
            dm_ms = float(np.mean(dm)) / 1000.0
            hm_ms = float(np.mean(hm)) / 1000.0
            min_ms = float(np.min(dm)) / 1000.0
            tps_dsp = (M * 1000.0) / dm_ms
            tps_host = (M * 1000.0) / hm_ms
            print(
                f"  [Throughput 40L M={M} ({n_calls:2d} calls = 32 tok)] DSP {dm_ms:6.2f} ms/call ({tps_dsp:6.2f} tok/s, min {min_ms:.2f}ms / {M*1000/min_ms:.1f}) | "
                f"Host {hm_ms:6.2f} ms/call ({tps_host:6.2f} tok/s) | {tps_dsp / (1000/d1_ms):.2f}x vs M=1!",
                flush=True,
            )

        # 3. FULL 40L HYBRID GDN+ATTN EXACT SPECULATIVE DECODING (DSP-side GDN rollback!)
        backend.reset()
        for tid in test_toks[:2]:
            backend.append(tid)
        backend.append(test_toks[5])
        ref_rb = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
        ref_rb_top1 = int(np.argmax(ref_rb))

        backend.reset()
        set_logits_host_access(chain_by_m[8], False)
        run_chain(chain_by_m[8], test_toks[:8], read_logits=False, flags=0x4000)
        d_com, h_com = commit_gdn_spec(chain_by_m[8], accepted=2)
        set_kv_len(2)
        backend.append(test_toks[5])
        got_rb = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
        got_rb_top1 = int(np.argmax(got_rb))
        rb_cos = float(np.dot(got_rb, ref_rb) / (np.linalg.norm(got_rb) * np.linalg.norm(ref_rb) + 1e-12))
        print(
            f"  [40L GDN Exact Rollback Gate (accept 2/8 + next M=1)] cos={rb_cos:.6f} | "
            f"top1={got_rb_top1} vs ref {ref_rb_top1} ({'MATCH' if got_rb_top1 == ref_rb_top1 else 'DIFF'}) | "
            f"DSP commit(2)={d_com/1000:.2f} ms (Host {h_com/1000:.2f} ms)",
            flush=True,
        )

        prompt_ids = [
            785, 29382, 34475, 429, 264, 11136, 429, 1084, 374, 264, 16176, 13,
            785, 29382, 34475, 429, 264, 11136, 429, 1084, 374, 264, 16176, 13,
        ]
        backend.reset()
        for tid in prompt_ids:
            backend.append(tid)
        g_ids = [int(backend.token.item())]
        t0 = time.perf_counter()
        for _ in range(31):
            backend.append(g_ids[-1])
            g_ids.append(int(backend.token.item()))
        t_greedy = (time.perf_counter() - t0) * 1000.0

        def draft_pld(hist, k=3):
            for ng in (3, 2, 1):
                if len(hist) < ng + 1:
                    continue
                pat = hist[-ng:]
                for pos in range(len(hist) - ng - 1, -1, -1):
                    if hist[pos : pos + ng] == pat:
                        cand = hist[pos + ng : pos + ng + k]
                        if len(cand) < k:
                            cand = cand + [hist[-1]] * (k - len(cand))
                        return cand
            return [hist[-1]] * k

        for M in (4, 8):
            set_logits_host_access(chain_by_m[M], False)
            backend.reset()
            history = list(prompt_ids)
            for tid in prompt_ids:
                backend.append(tid)
            s_ids = [int(backend.token.item())]
            history.append(s_ids[-1])
            k_draft = M - 1
            t_spec0 = time.perf_counter()
            ver_calls = 0
            total_accepted = 0
            commit_ms = []
            while len(s_ids) < 32:
                cur_len = backend.length
                draft = draft_pld(history, k=k_draft)
                batch = [s_ids[-1]] + draft
                preds, _, _ = run_chain(chain_by_m[M], batch, read_logits=False, flags=0x4000)
                ver_calls += 1
                accepted = 0
                for j in range(k_draft):
                    if preds[j] == draft[j]:
                        s_ids.append(preds[j])
                        history.append(preds[j])
                        accepted += 1
                        if len(s_ids) >= 32:
                            break
                    else:
                        s_ids.append(preds[j])
                        history.append(preds[j])
                        accepted += 1
                        break
                else:
                    if len(s_ids) < 32:
                        s_ids.append(preds[k_draft])
                        history.append(preds[k_draft])
                        accepted += 1
                dc, _ = commit_gdn_spec(chain_by_m[M], accepted=accepted)
                commit_ms.append(dc / 1000.0)
                set_kv_len(cur_len + accepted)
                total_accepted += accepted
            t_spec = (time.perf_counter() - t_spec0) * 1000.0
            exact_match = (s_ids[:32] == g_ids[:32])
            match_cnt = sum(1 for a, b in zip(s_ids[:32], g_ids[:32]) if a == b)
            print(
                f"  [40L E2E Exact Speculative Decode M={M}] exact_match_vs_M1={exact_match} ({match_cnt}/32) | "
                f"avg_accepted={total_accepted/ver_calls:.2f} tok/step ({ver_calls} calls for 31 tok) | "
                f"avg_commit={np.mean(commit_ms):.2f} ms | "
                f"Host wall={t_spec:.1f} ms ({31/(t_spec/1000):.1f} tok/s vs M=1 {31/(t_greedy/1000):.1f} tok/s = {(t_greedy/t_spec):.2f}x!)",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "build":
        build_35b_mtp()
    elif action == "bench":
        bench_35b_mtp()
    else:
        raise SystemExit(f"Unknown action {action!r}")
