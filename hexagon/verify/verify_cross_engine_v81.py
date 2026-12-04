"""Cross-Engine Full-Model Correctness & Precision Verification:
FlagMega Hexagon v81 (Decode M=1, Native Prefill pp256, Multi-Token Verify M=4/M=8)
vs Independent Third-Party `llama.cpp` Pure CPU Reference (`n_gpu_layers=0`, same `.gguf`, same token IDs).

Measures across full 151,936-dim vocabulary:
  1. Logits Cosine Similarity (min / avg)
  2. KL Divergence KL(P_cpu || P_v81) (avg / median)
  3. Top-1 Match Rate & Top-5 Overlap
  4. End-to-End Perplexity (PPL) on real multi-domain corpus (technical prose + Python code + math)
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from llamacpp_flagmega_hybrid import LlamaPrefillClient
from bench_mtp_verify_v81 import SPECS as DENSE_SPECS, OUT, SKEL
from bench_35b_40l_e2e import PART_SPLITS as SPLIT_35B, GGUF_PATH as GGUF_35B

CORPUS_TEXT = (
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


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = float(np.max(x64))
    lse = m + math.log(float(np.sum(np.exp(x64 - m))))
    return x64 - lse


def compare_logits(ref: np.ndarray, got: np.ndarray) -> dict[str, float]:
    r = ref.astype(np.float64)
    g = got.astype(np.float64)
    cos = float(np.dot(r, g) / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-12))
    lr = log_softmax_np(r)
    lg = log_softmax_np(g)
    pr = np.exp(lr)
    kl = float(np.sum(pr * (lr - lg)))
    kl = max(0.0, kl)
    top1_ref = int(np.argmax(r))
    top1_got = int(np.argmax(g))
    top5_ref = set(np.argpartition(r, -5)[-5:].tolist())
    top5_got = set(np.argpartition(g, -5)[-5:].tolist())
    return {
        "cos": cos,
        "kl": kl,
        "top1_match": 1.0 if top1_ref == top1_got else 0.0,
        "top5_overlap": len(top5_ref & top5_got) / 5.0,
        "top1_ref": top1_ref,
        "top1_got": top1_got,
        "max_abs": float(np.max(np.abs(r - g))),
        "finite": 1.0 if bool(np.isfinite(got).all()) else 0.0,
    }


def compute_ppl(logits_list: list[np.ndarray], tokens: list[int]) -> float:
    nll = []
    for t in range(len(logits_list) - 1):
        ls = log_softmax_np(logits_list[t])
        nll.append(-float(ls[tokens[t + 1]]))
    return math.exp(float(np.mean(nll)))


def run_llama_cpu_reference(gguf_path: Path, n_eval: int, need_pf256: bool = True):
    print(f"\n[Phase 1: Independent llama.cpp PURE CPU Reference] {gguf_path.name} (n_eval={n_eval})", flush=True)
    t0 = time.perf_counter()
    cli = LlamaPrefillClient(
        gguf_path,
        n_ctx=1024,
        n_batch=256,
        n_ubatch=256,
        n_gpu_layers=0,
        n_threads=12,
        dev_name="CPU",
        no_host=False,
    )
    try:
        toks = cli.tokenize(CORPUS_TEXT, add_special=False)
        while len(toks) < max(256, n_eval):
            toks = toks + toks
        toks_pf256 = toks[:256]
        toks_eval = toks[:n_eval]
        print(f"  Tokenized corpus: {len(toks)} tok | eval={len(toks_eval)} | vocab={cli.vocab_size} | load={time.perf_counter()-t0:.1f}s", flush=True)

        # Token-by-token CPU reference logits & PPL
        cli.clear()
        ref_dec = []
        td0 = time.perf_counter()
        for pos, tid in enumerate(toks_eval):
            _, lg, _ = cli.decode_step(tid, pos, need_logits=True)
            ref_dec.append(lg.copy())
        ref_ppl = compute_ppl(ref_dec, toks_eval)
        print(f"  CPU Decode {n_eval} tok done in {time.perf_counter()-td0:.1f}s | CPU PPL = {ref_ppl:.4f}", flush=True)

        # Batch prefill 256 CPU reference logits
        ref_pf256 = None
        if need_pf256:
            cli.clear()
            _, lg_pf, ms_pf = cli.prefill(toks_pf256, need_logits=True)
            ref_pf256 = lg_pf.copy()
            print(f"  CPU Prefill 256 done in {ms_pf:.1f} ms | top1={int(np.argmax(ref_pf256))}", flush=True)

        return {
            "toks_eval": toks_eval,
            "toks_pf256": toks_pf256,
            "ref_dec": ref_dec,
            "ref_ppl": ref_ppl,
            "ref_pf256": ref_pf256,
            "vocab_size": cli.vocab_size,
        }
    finally:
        cli.close()
        gc.collect()


def eval_flagmega_model(key: str, ref: dict, n_eval: int):
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    print(f"\n[Phase 2: FlagMega Hexagon v81 Verification] model={key}", flush=True)
    toks_eval = ref["toks_eval"]
    toks_pf256 = ref["toks_pf256"]
    ref_dec = ref["ref_dec"]
    ref_pf256 = ref["ref_pf256"]
    vocab_cpu = ref["vocab_size"]

    if key in ("1.7b", "4b"):
        cfg = DENSE_SPECS[key]
        work: Path = cfg["work"]
        splits = cfg["splits"]
        dec_dirs = [work / f"dec_{p}" for p, _, _ in splits]
        pf256_dirs = [work / f"pf256_{p}" for p, _, _ in splits]
        ver4_dirs = [work / f"ver4_{p}" for p, _, _ in splits]
        ver8_dirs = [work / f"ver8_{p}" for p, _, _ in splits]
        native_so = work / f"lib{key.replace('.', 'p')}_native_pf256.so"
        native_stg = OUT / f"stage_{key.replace('.', 'p')}_native"
        native_cat = f"fmnat{key.replace('.', 'p')}.cat"
        mtp_so = work / cfg["so_name"]
        mtp_stg = OUT / f"stage_{key.replace('.', 'p')}_mtp_xchk"
        mtp_cat = f"fmmx{key.replace('.', 'p')}.cat"
        delayed = "0"
    else:
        work = OUT / "art_35b_40l"
        splits = [(p, None, ls) for p, ls, _ in SPLIT_35B]
        dec_dirs = [work / f"dec_{p}" for p, _, _ in SPLIT_35B]
        pf256_dirs = [work / f"pf256_{p}" for p, _, _ in SPLIT_35B]
        ver4_dirs = [work / f"ver4_{p}" for p, _, _ in SPLIT_35B]
        ver8_dirs = [work / f"ver8_{p}" for p, _, _ in SPLIT_35B]
        native_so = work / "lib35b_40l.so"
        native_stg = OUT / "stage_35b_40l"
        native_cat = "fm35b40l.cat"
        mtp_so = work / "lib35b_40l_mtp.so"
        mtp_stg = OUT / "stage_35b_40l_mtp"
        mtp_cat = "fm35bmtp.cat"
        delayed = "1"

    n_parts = len(splits)
    results = {"model": key, "n_eval": n_eval, "cpu_ppl": ref["ref_ppl"]}

    # 2A + 2B: Native Decode M=1 + Native Prefill pp256 (same session!)
    package_and_sign(native_stg, [SKEL, native_so], cat_name=native_cat)
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{native_stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = delayed
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    be = HexagonPipelineBackend(
        dec_dirs,
        prefill=(pf256_dirs,),
        session_groups=[(str(native_stg / native_so.name), list(range(n_parts)))],
    )
    try:
        # Decode M=1 over toks_eval
        be.reset()
        v81_dec = []
        metrics_dec = []
        for t, tid in enumerate(toks_eval):
            be.append(tid)
            lg = be.logits.detach().cpu().float().numpy().reshape(-1)[:vocab_cpu].copy()
            v81_dec.append(lg)
            metrics_dec.append(compare_logits(ref_dec[t], lg))
        v81_ppl = compute_ppl(v81_dec, toks_eval)
        ppl_rel = abs(v81_ppl - ref["ref_ppl"]) / ref["ref_ppl"] * 100.0
        cos_arr = [m["cos"] for m in metrics_dec]
        kl_arr = [m["kl"] for m in metrics_dec]
        t1_rate = float(np.mean([m["top1_match"] for m in metrics_dec])) * 100.0
        t5_rate = float(np.mean([m["top5_overlap"] for m in metrics_dec])) * 100.0
        fin_ok = all(m["finite"] == 1.0 for m in metrics_dec)
        results["decode"] = {
            "cos_min": float(np.min(cos_arr)),
            "cos_avg": float(np.mean(cos_arr)),
            "kl_avg": float(np.mean(kl_arr)),
            "kl_med": float(np.median(kl_arr)),
            "top1_pct": t1_rate,
            "top5_pct": t5_rate,
            "v81_ppl": v81_ppl,
            "ppl_diff_pct": ppl_rel,
            "finite": fin_ok,
        }
        print(
            f"  [Decode M=1 vs llama.cpp CPU ({n_eval} tok)] "
            f"cos avg={np.mean(cos_arr):.6f} (min={np.min(cos_arr):.6f}) | "
            f"KL avg={np.mean(kl_arr):.5f} (med={np.median(kl_arr):.5f}) | "
            f"Top1={t1_rate:.1f}% | Top5={t5_rate:.1f}% | "
            f"PPL: v81={v81_ppl:.4f} vs CPU={ref['ref_ppl']:.4f} (delta={ppl_rel:.3f}%) | finite={fin_ok}",
            flush=True,
        )

        # Native Prefill pp256 vs llama.cpp CPU
        be.reset()
        pf_chain = dict(be.prefill_sets)[256]
        t_in = torch.tensor(toks_pf256, dtype=torch.int32)
        pf_chain[0].views[pf_chain[0].first_name].copy_(t_in.reshape(pf_chain[0].views[pf_chain[0].first_name].shape))
        st, _, _ = pf_chain[0].session.launch_chain([(p.arguments, p.program) for p in pf_chain])
        if st:
            raise RuntimeError(f"pf256 launch failed: {st}")
        last_p = pf_chain[-1]
        lg_pf = last_p.views[last_p.results[0]].detach().cpu().float().numpy().reshape(-1)[-vocab_cpu:].copy()
        m_pf_cpu = compare_logits(ref_pf256, lg_pf)
        results["pf256_vs_cpu"] = m_pf_cpu
        print(
            f"  [Native Prefill pp256 vs llama.cpp CPU] "
            f"cos={m_pf_cpu['cos']:.6f} | KL={m_pf_cpu['kl']:.5f} | "
            f"top1={m_pf_cpu['top1_got']} vs CPU {m_pf_cpu['top1_ref']} ({'MATCH' if m_pf_cpu['top1_match'] else 'DIFF'}) | "
            f"top5={m_pf_cpu['top5_overlap']*100:.0f}% | finite={bool(m_pf_cpu['finite'])}",
            flush=True,
        )
        if n_eval >= 256:
            m_pf_dec = compare_logits(v81_dec[255], lg_pf)
            results["pf256_vs_v81dec"] = m_pf_dec
            print(
                f"  [Native Prefill pp256 vs FlagMega Decode] "
                f"cos={m_pf_dec['cos']:.6f} | KL={m_pf_dec['kl']:.5f} | "
                f"top1={m_pf_dec['top1_got']} vs dec {m_pf_dec['top1_ref']} ({'MATCH' if m_pf_dec['top1_match'] else 'DIFF'})",
                flush=True,
            )
    finally:
        be.close()
        gc.collect()

    # 2C: Multi-Token Verify M=4 & M=8 vs llama.cpp CPU (after 32 tokens of real context!)
    if mtp_so.is_file():
        package_and_sign(mtp_stg, [SKEL, mtp_so], cat_name=mtp_cat)
        os.environ["ADSP_LIBRARY_PATH"] = f"{mtp_stg};{SDK_MCDM}\\CDSP"
        be2 = HexagonPipelineBackend(
            dec_dirs,
            prefill=(ver4_dirs, ver8_dirs),
            session_groups=[(str(mtp_stg / mtp_so.name), list(range(n_parts)))],
        )
        try:
            ch_map = dict(be2.prefill_sets)
            ctx_n = 32
            for M in (4, 8):
                be2.reset()
                for tid in toks_eval[:ctx_n]:
                    be2.append(tid)
                ch = ch_map[M]
                t_in = torch.tensor(toks_eval[ctx_n : ctx_n + M], dtype=torch.int32)
                ch[0].views[ch[0].first_name].copy_(t_in.reshape(ch[0].views[ch[0].first_name].shape))
                st, _, _ = ch[0].session.launch_chain([(p.arguments, p.program) for p in ch])
                if st:
                    raise RuntimeError(f"ver{M} launch failed: {st}")
                last_p = ch[-1]
                lg_m = last_p.views[last_p.results[0]].detach().cpu().float().numpy().reshape(M, -1)[:, :vocab_cpu]
                ms = [compare_logits(ref_dec[ctx_n + i], lg_m[i]) for i in range(M)]
                c_min = min(x["cos"] for x in ms)
                c_avg = float(np.mean([x["cos"] for x in ms]))
                kl_avg = float(np.mean([x["kl"] for x in ms]))
                t1 = sum(int(x["top1_match"]) for x in ms)
                t5 = float(np.mean([x["top5_overlap"] for x in ms])) * 100.0
                results[f"ver{M}_vs_cpu"] = {
                    "cos_min": c_min, "cos_avg": c_avg, "kl_avg": kl_avg,
                    "top1": f"{t1}/{M}", "top5_pct": t5,
                }
                print(
                    f"  [Verify M={M} (ctx={ctx_n}) vs llama.cpp CPU] "
                    f"cos avg={c_avg:.6f} (min={c_min:.6f}) | KL avg={kl_avg:.5f} | "
                    f"top1={t1}/{M} | top5={t5:.0f}%",
                    flush=True,
                )
        finally:
            be2.close()
            gc.collect()

    return results


def main():
    import subprocess
    args = sys.argv[1:]
    if len(args) >= 3 and args[0] == "--cpu-only":
        key, out_npz = args[1], Path(args[2])
        gguf, n_eval = (DENSE_SPECS[key]["gguf"], 256) if key in DENSE_SPECS else (GGUF_35B, 140)
        ref = run_llama_cpu_reference(gguf, n_eval=n_eval, need_pf256=True)
        np.savez(
            out_npz,
            toks_eval=np.array(ref["toks_eval"], dtype=np.int32),
            toks_pf256=np.array(ref["toks_pf256"], dtype=np.int32),
            ref_dec=np.stack(ref["ref_dec"], axis=0),
            ref_pf256=ref["ref_pf256"],
            ref_ppl=np.array([ref["ref_ppl"]], dtype=np.float64),
            vocab_size=np.array([ref["vocab_size"]], dtype=np.int32),
        )
        return
    if len(args) >= 3 and args[0] == "--v81-only":
        key, in_npz = args[1], Path(args[2])
        d = np.load(in_npz)
        ref = {
            "toks_eval": d["toks_eval"].tolist(),
            "toks_pf256": d["toks_pf256"].tolist(),
            "ref_dec": [d["ref_dec"][i] for i in range(d["ref_dec"].shape[0])],
            "ref_pf256": d["ref_pf256"],
            "ref_ppl": float(d["ref_ppl"][0]),
            "vocab_size": int(d["vocab_size"][0]),
        }
        eval_flagmega_model(key, ref, n_eval=len(ref["toks_eval"]))
        return

    targets = args if args else ["1.7b", "4b", "35b"]
    all_res = []
    for key in targets:
        if key == "35b":
            # Isolate 20.89 GB llama.cpp CPU and FlagMega v81 into separate processes for 32 GB RAM hosts
            npz = OUT / "tmp_35b_cpu_ref.npz"
            subprocess.run([sys.executable, __file__, "--cpu-only", "35b", str(npz)], check=True)
            subprocess.run([sys.executable, __file__, "--v81-only", "35b", str(npz)], check=True)
            if npz.exists():
                npz.unlink()
            continue
        if key == "1.7b":
            gguf, n_eval = DENSE_SPECS["1.7b"]["gguf"], 256
        elif key == "4b":
            gguf, n_eval = DENSE_SPECS["4b"]["gguf"], 256
        else:
            raise SystemExit(f"Unknown model {key!r}")
        ref = run_llama_cpu_reference(gguf, n_eval=n_eval, need_pf256=True)
        res = eval_flagmega_model(key, ref, n_eval=n_eval)
        all_res.append(res)

    print("\n================ CROSS-ENGINE SUMMARY (FlagMega v81 vs llama.cpp CPU) ================", flush=True)
    for r in all_res:
        d = r["decode"]
        p = r["pf256_vs_cpu"]
        v8 = r.get("ver8_vs_cpu", {})
        print(
            f"  {r['model']:4s} | Dec({r['n_eval']}tok): cos={d['cos_avg']:.6f} KL={d['kl_avg']:.5f} "
            f"Top1={d['top1_pct']:.1f}% PPL={d['v81_ppl']:.4f} vs CPU {r['cpu_ppl']:.4f} (dPPL={d['ppl_diff_pct']:.3f}%) | "
            f"pf256: cos={p['cos']:.6f} KL={p['kl']:.5f} top1={'MATCH' if p['top1_match'] else 'DIFF'} | "
            f"ver8: cos={v8.get('cos_avg', 0):.6f} top1={v8.get('top1', '-')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
