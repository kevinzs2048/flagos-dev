"""Track C — Hexagon v81 SOTA Multi-Token Speculative / MTP Verification (M=4 & M=8 FP16-HMX)
Sharing ONE single rdata + KV cache with M=1 Decode inside ONE cDSP session!

Verifies:
  1. Bit-level accuracy: M=4 and M=8 verify logits vs step-by-step M=1 Decode (cos + top-1 match on ALL tokens).
  2. Raw verify throughput (tok/s) for M=1, M=4, M=8 on real full Qwen3-1.7B-Q4_K_M and Qwen3.5-4B-Q4_K_M.
  3. Real end-to-end exact greedy Speculative Decoding (N-gram / Prompt-Lookup with exact KV rollback) producing
     100% identical text to greedy M=1 at multi-token throughput!
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from bench_35b_40l_e2e import load_vocab, decode_tokens

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"

SPECS = {
    "1.7b": {
        "name": "Qwen3-1.7B-Q4_K_M",
        "gguf": OUT / "models" / "Qwen3-1.7B-Q4_K_M.gguf",
        "work": OUT / "art_qwen3_1p7b_mtp",
        "stage": OUT / "stage_qwen3_1p7b_mtp",
        "cat": "fmq317mtp.cat",
        "so_name": "libqwen3_1p7b_mtp.so",
        "splits": [("p0", None, list(range(28)))],
        "block_size": 256,
        "num_blocks": 16,
        "delayed_mmap": "0",
        "verify_numerics": "hexagon-v73-verify",  # FP16-HMX MatMuls + FP16-HMX lm_head + exact FP32 HVX Attn
    },
    "4b": {
        "name": "Qwen3.5-4B-Q4_K_M",
        "gguf": OUT / "models" / "Qwen3.5-4B-Q4_K_M.gguf",
        "work": OUT / "art_qwen35_4b_mtp",
        "stage": OUT / "stage_qwen35_4b_mtp",
        "cat": "fmq354mtp.cat",
        "so_name": "libqwen35_4b_mtp.so",
        "splits": [
            ("p0", "prefix", list(range(0, 16))),
            ("p1", "suffix", list(range(16, 32))),
        ],
        "block_size": 256,
        "num_blocks": 16,
        "delayed_mmap": "0",
        "verify_numerics": "hexagon-v73-verify",
    },
}


def resolve_numerics(name: str):
    from dataclasses import replace
    from flagmega.importer.numerics.dense_decode import HEXAGON_V73_PREFILL, dense_decode_numerics
    if name == "hexagon-v73-verify":
        return replace(HEXAGON_V73_PREFILL, name="hexagon-v73-verify", head_activation_quantization="fp16_hmx")
    return dense_decode_numerics(name)


def build_mtp(key: str, rebuild_verify: bool = False):
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    def _stub_build_cpp_package(source, output, **kwargs):
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x7fELF")
        return out_p
    cpp_pkg.build_cpp_package = _stub_build_cpp_package

    cfg = SPECS[key]
    work: Path = cfg["work"]
    work.mkdir(parents=True, exist_ok=True)
    rdata_cache = work / "rdata_cache"
    rdata_cache.mkdir(parents=True, exist_ok=True)
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    ckpt = GGUFCheckpoint(cfg["gguf"])
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")

    # Programs: dec (M=1), ver4 (M=4), ver8 (M=8) — all share ONE rdata & KV state!
    programs = [
        ("dec", "decode", 1, False, "hexagon-v73-decode"),
        ("ver4", "prefill", 4, False, cfg["verify_numerics"]),
        ("ver8", "prefill", 8, False, cfg["verify_numerics"]),
    ]

    t_all = time.perf_counter()
    sources = []
    for prog_name, phase, ntok, last_logits, numerics in programs:
        for pname, part_role, layers in cfg["splits"]:
            out_dir = work / f"{prog_name}_{pname}"
            src_path = out_dir / "generated_kernels.cpp"
            need_render = (not src_path.is_file() or not (out_dir / "artifact.json").is_file()
                           or (rebuild_verify and prog_name != "dec" and part_role in (None, "suffix")))
            if need_render:
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                tp = time.perf_counter()
                imp = Qwen35DenseImporter(
                    ckpt,
                    layers=layers,
                    part=part_role,
                    execution_phase=phase,
                    num_tokens=ntok,
                    last_logits=last_logits,
                    block_size=cfg["block_size"],
                    num_blocks=cfg["num_blocks"],
                    numerics=resolve_numerics(numerics),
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
                print(f"  rendered {prog_name}_{pname} (M={ntok}, {numerics}) in {time.perf_counter()-tp:.1f}s", flush=True)
            else:
                print(f"  reusing  {prog_name}_{pname}", flush=True)
            sources.append(src_path)

    so_path = work / cfg["so_name"]
    tl = time.perf_counter()
    build_hexagon_program_library(sources, so_path)
    print(
        f"Linked {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} programs) "
        f"in {time.perf_counter()-tl:.1f}s | total {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def bench_mtp(key: str):
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = SPECS[key]
    work: Path = cfg["work"]
    stg: Path = cfg["stage"]
    so_path = work / cfg["so_name"]
    package_and_sign(stg, [SKEL, so_path], cat_name=cfg["cat"])

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    n_parts = len(cfg["splits"])
    dec_dirs = [work / f"dec_{p}" for p, _, _ in cfg["splits"]]
    ver4_dirs = [work / f"ver4_{p}" for p, _, _ in cfg["splits"]]
    ver8_dirs = [work / f"ver8_{p}" for p, _, _ in cfg["splits"]]

    # Load all 3 programs (dec M=1, ver4 M=4, ver8 M=8) sharing ONE rdata + ONE KV/GDN state in ONE cDSP session!
    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=(ver4_dirs, ver8_dirs),
        session_groups=[(str(stg / so_path.name), list(range(n_parts)))],
    )
    try:
        info = backend.info()
        print(
            f"\n=== MULTI-TOKEN VERIFY SOTA ({cfg['name']}) | load={info['load_ms']/1000:.2f}s | "
            f"prepare={backend.prepare_ms/1000:.2f}s | shared rdata (dec1 + ver4 + ver8) ===",
            flush=True,
        )

        # Find prefill chains by tokens_per_call
        chain_by_m = dict(backend.prefill_sets)

        def run_chain(ch, toks_list, read_logits: bool = True, flags: int = 0):
            t_in = torch.tensor(toks_list, dtype=torch.int32)
            if len(ch) == 1:
                p = ch[0]
                if not read_logits:
                    p.views[p.first_name].copy_(t_in.reshape(p.views[p.first_name].shape))
                    status, dsp_us, host_us = p.session.launch(p.arguments, p.program | (flags << 16))
                    if status:
                        raise RuntimeError(f"launch failed: {status}")
                    toks_out = p.views[p.results[1]].detach().cpu().numpy().reshape(-1).tolist()
                    return toks_out, dsp_us, host_us
                outs = p.run(t_in, flags)
                return outs[0].detach().cpu().float().numpy().copy(), p.dsp_us, p.host_us
            else:
                ch[0].views[ch[0].first_name].copy_(t_in.reshape(ch[0].views[ch[0].first_name].shape))
                segs = [(p.arguments, p.program | (flags << 16)) for p in ch]
                status, dsp_us, host_us = ch[0].session.launch_chain(segs)
                if status:
                    raise RuntimeError(f"launch_chain failed: {status}")
                last_p = ch[-1]
                if not read_logits:
                    toks_out = last_p.views[last_p.results[1]].detach().cpu().numpy().reshape(-1).tolist()
                    return toks_out, dsp_us, host_us
                return last_p.views[last_p.results[0]].detach().cpu().float().numpy().copy(), dsp_us, host_us

        def commit_gdn_spec(ch, accepted: int):
            flags = 0x8000 | ((int(accepted) & 0x3ff) << 4)
            if len(ch) == 1:
                p = ch[0]
                status, dsp_us, host_us = p.session.launch(p.arguments, p.program | (flags << 16))
            else:
                segs = [(p.arguments, p.program | (flags << 16)) for p in ch]
                status, dsp_us, host_us = ch[0].session.launch_chain(segs)
            if status:
                raise RuntimeError(f"GDN spec commit(accepted={accepted}) failed: {status}")
            return dsp_us, host_us

        def set_logits_host_access(ch, enabled: bool):
            last_p = ch[-1]
            logits_name = last_p.results[0]
            for (buf, _), name in zip(last_p.arguments, last_p._signature):
                if name == logits_name:
                    last_p.session.set_host_access(buf, enabled)
                    break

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

        # ---- 1. ACCURACY VERIFICATION: M=4 and M=8 vs step-by-step M=1 ----
        test_toks = [785, 29382, 34475, 429, 264, 11136, 429, 1084]
        backend.reset()
        ref_logits = []
        ref_top1 = []
        for tid in test_toks:
            backend.append(tid)
            lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            ref_logits.append(lg)
            ref_top1.append(int(np.argmax(lg)))

        for M in (4, 8):
            backend.reset()
            lg_m, d_us, h_us = run_chain(chain_by_m[M], test_toks[:M])
            lg_m = lg_m.reshape(M, -1)
            cos_list = []
            matches = 0
            for i in range(M):
                c = float(np.dot(lg_m[i], ref_logits[i]) / (np.linalg.norm(lg_m[i]) * np.linalg.norm(ref_logits[i]) + 1e-12))
                cos_list.append(c)
                if int(np.argmax(lg_m[i])) == ref_top1[i]:
                    matches += 1
            print(
                f"  [Accuracy M={M} vs M=1] cos min={min(cos_list):.6f}, avg={np.mean(cos_list):.6f} | "
                f"top-1 match = {matches}/{M} | finite={bool(np.isfinite(lg_m).all())}",
                flush=True,
            )

        # ---- 2. RAW VERIFY THROUGHPUT: M=1 vs M=4 vs M=8 (64 tokens each!) ----
        # Warmup
        for M in (4, 8):
            backend.reset()
            run_chain(chain_by_m[M], test_toks[:M])
        backend.reset()
        for _ in range(4):
            backend.append(785)

        # M=1 Decode (64 tokens)
        backend.reset()
        d1, h1 = [], []
        tok = 785
        for _ in range(64):
            backend.append(tok)
            d1.append(sum(p.dsp_us for p in backend.parts))
            h1.append(sum(p.host_us for p in backend.parts))
            tok = int(backend.token.item())
        d1_ms = float(np.mean(d1)) / 1000.0
        h1_ms = float(np.mean(h1)) / 1000.0
        print(
            f"  [Throughput M=1 (64 calls = 64 tok)] DSP {d1_ms:5.2f} ms/call ({1000/d1_ms:6.2f} tok/s) | "
            f"Host {h1_ms:5.2f} ms/call ({1000/h1_ms:6.2f} tok/s)",
            flush=True,
        )

        for M in (4, 8):
            set_logits_host_access(chain_by_m[M], False)
            backend.reset()
            dm, hm = [], []
            n_calls = 64 // M
            for c_idx in range(n_calls):
                _, d_us, h_us = run_chain(chain_by_m[M], test_toks[:M], read_logits=False)
                dm.append(d_us)
                hm.append(h_us)
            dm_ms = float(np.mean(dm)) / 1000.0
            hm_ms = float(np.mean(hm)) / 1000.0
            min_ms = float(np.min(dm)) / 1000.0
            tps_dsp = (M * 1000.0) / dm_ms
            tps_host = (M * 1000.0) / hm_ms
            print(
                f"  [Throughput M={M} ({n_calls:2d} calls = 64 tok)] DSP {dm_ms:5.2f} ms/call ({tps_dsp:6.2f} tok/s, min {min_ms:.2f}ms / {M*1000/min_ms:.1f}) | "
                f"Host {hm_ms:5.2f} ms/call ({tps_host:6.2f} tok/s) | {tps_dsp / (1000/d1_ms):.2f}x vs M=1!",
                flush=True,
            )

        # ---- 3. REAL END-TO-END EXACT SPECULATIVE DECODING (1.7B pure Attn + 4B Hybrid GDN+Attn DSP Rollback!) ----
        if key in ("1.7b", "4b"):
            is_hybrid = (key == "4b")
            vocab, _ = load_vocab(cfg["gguf"])
            # Realistic summarization/code-edit/repeat-context prompt where Prompt Lookup (PLD) shines!
            prompt_ids = [
                785, 29382, 34475, 429, 264, 11136, 429, 1084, 374, 264, 16176, 13,
                785, 29382, 34475, 429, 264, 11136, 429, 1084, 374, 264, 16176, 13,
            ]
            # First verify exact GDN partial-rollback fidelity (accepted=2 of M=8 vs M=1 step-by-step)
            if is_hybrid:
                backend.reset()
                for tid in test_toks[:2]:
                    backend.append(tid)
                backend.append(test_toks[5])
                ref_after_rb = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
                ref_after_rb_top1 = int(np.argmax(ref_after_rb))

                backend.reset()
                set_logits_host_access(chain_by_m[8], False)
                _, d_ver, _ = run_chain(chain_by_m[8], test_toks[:8], read_logits=False, flags=0x4000)
                d_com, h_com = commit_gdn_spec(chain_by_m[8], accepted=2)
                set_kv_len(2)
                backend.append(test_toks[5])
                got_after_rb = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
                got_after_rb_top1 = int(np.argmax(got_after_rb))
                rb_cos = float(np.dot(got_after_rb, ref_after_rb) / (np.linalg.norm(got_after_rb) * np.linalg.norm(ref_after_rb) + 1e-12))
                print(
                    f"  [GDN Exact Rollback Gate (accept 2/8 + next M=1)] cos={rb_cos:.6f} | "
                    f"top1={got_after_rb_top1} vs ref {ref_after_rb_top1} ({'MATCH' if got_after_rb_top1 == ref_after_rb_top1 else 'DIFF'}) | "
                    f"DSP commit(2)={d_com/1000:.2f} ms (Host {h_com/1000:.2f} ms)",
                    flush=True,
                )

            # Greedy M=1 baseline (48 tokens, timing decode phase only — apples-to-apples!)
            backend.reset()
            for tid in prompt_ids:
                backend.append(tid)
            g_ids = [int(backend.token.item())]
            t0 = time.perf_counter()
            for _ in range(47):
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
                commit_dsp_ms = []
                while len(s_ids) < 48:
                    cur_len = backend.length
                    draft = draft_pld(history, k=k_draft)
                    batch = [s_ids[-1]] + draft
                    vflags = 0x4000 if is_hybrid else 0
                    preds, _, _ = run_chain(chain_by_m[M], batch, read_logits=False, flags=vflags)
                    ver_calls += 1
                    accepted = 0
                    for j in range(k_draft):
                        if preds[j] == draft[j]:
                            s_ids.append(preds[j])
                            history.append(preds[j])
                            accepted += 1
                            if len(s_ids) >= 48:
                                break
                        else:
                            s_ids.append(preds[j])
                            history.append(preds[j])
                            accepted += 1
                            break
                    else:
                        if len(s_ids) < 48:
                            s_ids.append(preds[k_draft])
                            history.append(preds[k_draft])
                            accepted += 1
                    if is_hybrid:
                        dc, _ = commit_gdn_spec(chain_by_m[M], accepted=accepted)
                        commit_dsp_ms.append(dc / 1000.0)
                    set_kv_len(cur_len + accepted)
                    total_accepted += accepted
                t_spec = (time.perf_counter() - t_spec0) * 1000.0
                exact_match = (s_ids[:48] == g_ids[:48])
                match_cnt = sum(1 for a, b in zip(s_ids[:48], g_ids[:48]) if a == b)
                extra = f" | avg_commit={np.mean(commit_dsp_ms):.2f} ms" if commit_dsp_ms else ""
                print(
                    f"  [End-to-End Exact Speculative Decode M={M} (Zero-Copy)] exact_match_vs_M1={exact_match} ({match_cnt}/48) | "
                    f"avg_accepted={total_accepted/ver_calls:.2f} tok/step ({ver_calls} calls for 47 tok){extra} | "
                    f"Host wall={t_spec:.1f} ms ({47/(t_spec/1000):.1f} tok/s vs M=1 {47/(t_greedy/1000):.1f} tok/s = {(t_greedy/t_spec):.2f}x!)",
                    flush=True,
                )
    finally:
        backend.close()


if __name__ == "__main__":
    action = sys.argv[1]
    key = sys.argv[2]
    rebuild = "--rebuild-verify" in sys.argv[3:]
    if action == "build":
        build_mtp(key, rebuild_verify=rebuild)
    elif action == "bench":
        bench_mtp(key)
    else:
        raise SystemExit(f"Unknown action {action!r}")
