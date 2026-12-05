"""Cross-Engine Long-Context (1K & 4K) Accuracy Verification:
FlagMega Hexagon v81 (Iter 6A) vs Independent llama.cpp PURE CPU (`n_gpu_layers=0`, same `.gguf`).
Verifies pp1024, pp4096, and 16-step greedy decode @ kv=4096 across Qwen3-1.7B, Qwen3.5-4B, and MiniCPM5-15B-A2.5B.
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
from bench_longctx_v81 import MODELS, OUT, SKEL, SDK_MCDM, package_and_sign
from llamacpp_flagmega_hybrid import LlamaPrefillClient
from verify_cross_engine_v81 import CORPUS_TEXT, compare_logits


def verify_model(key: str, chunk: int, lengths=(1024, 4096), greedy_steps: int = 16) -> None:
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = MODELS[key]
    gguf: Path = cfg["gguf"]
    work: Path = cfg["work"]
    splits = cfg["splits"]
    so_path = work / f"lib{key.replace('.', 'p')}_pf{chunk}_8k.so"

    print(f"\n================ CROSS-ENGINE LONG-CTX VERIFY: {cfg['name']} (PF{chunk}) ================", flush=True)

    # 1. Independent llama.cpp pure CPU reference
    cli = LlamaPrefillClient(
        gguf,
        n_ctx=max(lengths) + 128,
        n_batch=512,
        n_ubatch=512,
        n_gpu_layers=0,
        n_threads=12,
        dev_name="CPU",
        no_host=False,
    )
    cpu_refs = {}
    cpu_greedy = []
    try:
        base_toks = cli.tokenize(CORPUS_TEXT, add_special=False)
        toks_all = []
        while len(toks_all) < max(lengths):
            toks_all.extend(base_toks)
        for plen in lengths:
            prompt = toks_all[:plen]
            cli.clear()
            t0 = time.perf_counter()
            _, lg, _ = cli.prefill(prompt, need_logits=True)
            cpu_refs[plen] = lg.copy()
            print(f"  [CPU ref pp{plen:4d}] {time.perf_counter()-t0:.1f}s | top1={int(np.argmax(lg))}", flush=True)
            if plen == max(lengths) and greedy_steps > 0:
                tok = int(np.argmax(lg))
                cpu_greedy.append(tok)
                for s in range(greedy_steps - 1):
                    _, lg_d, _ = cli.decode_step(tok, plen + s, need_logits=True)
                    tok = int(np.argmax(lg_d))
                    cpu_greedy.append(tok)
    finally:
        cli.close()
        gc.collect()

    # 2. FlagMega Hexagon v81
    package_and_sign(cfg["stage"], [SKEL, so_path], cat_name=cfg["cat"])
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{cfg['stage']};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    dec_dirs = [work / f"dec_{p}" for p, _, _ in splits]
    pf_dirs = [work / f"pf{chunk}_{p}" for p, _, _ in splits]
    be = HexagonPipelineBackend(
        dec_dirs,
        prefill=(pf_dirs,),
        session_groups=[(str(cfg["stage"] / so_path.name), list(range(len(splits))))],
    )
    try:
        for plen in lengths:
            prompt = toks_all[:plen]
            be.reset()
            t0 = time.perf_counter()
            be.prefill(prompt)
            ms = (time.perf_counter() - t0) * 1000.0
            got = be.logits.float().cpu().numpy().reshape(-1).copy()
            ref = cpu_refs[plen].reshape(-1)
            n = min(len(ref), len(got))
            m = compare_logits(ref[:n], got[:n])
            print(
                f"  [v81 vs CPU pp{plen:4d}] wall={ms:7.1f} ms ({plen*1000/ms:6.1f} tok/s) | "
                f"cos={m['cos']:.6f} | KL={m['kl']:.5f} | top1={m['top1_got']} vs {m['top1_ref']} "
                f"({'MATCH' if m['top1_match'] else 'DIFF'}) | top5={m['top5_overlap']*100:.0f}% | fin={bool(m['finite'])}",
                flush=True,
            )
            if plen == max(lengths) and greedy_steps > 0:
                fm_greedy = [int(np.argmax(got[:n]))]
                tok = fm_greedy[0]
                for _ in range(greedy_steps - 1):
                    be.append(tok)
                    tok = int(be.token.item())
                    fm_greedy.append(tok)
                match_cnt = sum(1 for a, b in zip(fm_greedy, cpu_greedy) if a == b)
                prefix_cnt = 0
                for a, b in zip(fm_greedy, cpu_greedy):
                    if a == b:
                        prefix_cnt += 1
                    else:
                        break
                print(
                    f"  [Greedy @{plen} ({greedy_steps} tok)] match={match_cnt}/{greedy_steps} | "
                    f"exact_prefix={prefix_cnt}/{greedy_steps} | v81={fm_greedy[:8]} | cpu={cpu_greedy[:8]}",
                    flush=True,
                )
    finally:
        be.close()
        gc.collect()


if __name__ == "__main__":
    import traceback
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["1.7b:512", "4b:256", "minicpm5_15b:512"]
    for spec in targets:
        k, c = spec.split(":")
        try:
            verify_model(k, int(c))
        except Exception:
            traceback.print_exc(file=sys.stdout)
            sys.exit(1)
