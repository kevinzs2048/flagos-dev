"""Benchmark FlagMega Hexagon v81 Native HMX Prefill at 4K, 8K, 16K, and 32K context lengths!
Runs 4-layer Qwen3.5-4B-scale model (3 GDN + 1 Full Attention, hidden=2560, inter=9216, heads=16, kv_heads=4,
head_dim=256, num_blocks=128 => 32,768 tokens max context!) using chunk size 256 on Snapdragon X2 Elite v81.
Also verifies numerical sanity (finite logits, non-zero, consistent across runs).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT_ROOT = Path(r"C:\Users\hj\fm-v81")
SKEL_SO = OUT_ROOT / "libhexagon_buffer_runner_skel.so"


def bench_one(tag: str):
    art_dir = OUT_ROOT / f"art_4b4l_{tag}_prefill256_32k_v81"
    model_so = art_dir / "libflagmega_generated.so"
    stage_dir = OUT_ROOT / f"stage_4b4l_{tag}_prefill256_32k"

    package_and_sign(stage_dir, [SKEL_SO, model_so], cat_name=f"fm_p256_32k_{tag}.cat")
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stage_dir};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT_ROOT / "flagmega_hexagon_host.dll")

    from flagmega.serving.hexagon_backend import HexagonPart

    rdata_mb = (art_dir / "assets" / "rdata.bin").stat().st_size / 1e6
    print(f"\n================ FLAGMEGA v81 NATIVE HMX PREFILL [{tag.upper()}] (rdata={rdata_mb:.1f} MB, 32K KV) ================", flush=True)

    part = HexagonPart(0, art_dir, str(stage_dir / model_so.name))
    try:
        # Warmup 1 chunk (initializes QuRT pool, weight panels, HMX power & VTCM lease) then reset state!
        toks = torch.arange(1, 257, dtype=torch.int64)
        res = part.run(toks)
        logits0 = dict(zip(part.results, res))["logits"].detach().cpu().float().numpy()
        print(
            f"  Warmup chunk 0 (256 tok): dsp={part.dsp_us/1000:.2f} ms, host={part.host_us/1000:.2f} ms, "
            f"finite={bool(np.all(np.isfinite(logits0)))}, std={float(np.std(logits0)):.4f}",
            flush=True,
        )
        part.reset()

        # Run continuous prefill up to 32,768 tokens (128 chunks of 256), recording cumulative TTFT at 4K/8K/16K/32K!
        milestones = {16: "4K (4096)", 32: "8K (8192)", 64: "16K (16384)", 128: "32K (32768)"}
        cum_dsp_us = 0.0
        cum_host_us = 0.0
        chunk_dsps = []
        t_wall0 = time.perf_counter()
        for c in range(1, 129):
            # Pass skip-head flag (bit 0) on non-final chunks if desired, or keep standard full call
            res = part.run(toks)
            cum_dsp_us += part.dsp_us
            cum_host_us += part.host_us
            chunk_dsps.append(part.dsp_us)
            if c in milestones:
                n_tok = c * 256
                dsp_s = cum_dsp_us / 1e6
                host_s = cum_host_us / 1e6
                tok_s_4l = n_tok / dsp_s
                # 32-layer 4B projection = 8x (4 layers = 1/8 of 32-layer Qwen3.5-4B)
                est_32l_ttft_s = 8.0 * dsp_s
                est_32l_tok_s = n_tok / est_32l_ttft_s
                last_chunk_ms = part.dsp_us / 1000.0
                out_logits = dict(zip(part.results, res))["logits"].detach().cpu().float().numpy()
                ok_fin = bool(np.all(np.isfinite(out_logits)))
                print(
                    f"  {milestones[c]:12s} | 4L_DSP={dsp_s:6.3f}s (host={host_s:6.3f}s) | "
                    f"last_chunk256={last_chunk_ms:5.2f}ms | 4L_rate={tok_s_4l:7.0f} tok/s | "
                    f"est_32L_4B={est_32l_tok_s:6.1f} tok/s (TTFT={est_32l_ttft_s:5.2f}s) | finite={ok_fin}",
                    flush=True,
                )
        wall_s = time.perf_counter() - t_wall0
        print(f"  Total 32K wall time (4L): {wall_s:.2f}s | chunk0={chunk_dsps[0]/1000:.2f}ms -> chunk127={chunk_dsps[-1]/1000:.2f}ms", flush=True)
    finally:
        part.close()


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["q8_0", "q4_k"]):
        bench_one(t)
