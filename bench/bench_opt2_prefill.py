"""Sprint 2 verification & benchmark for OPT #2A/2B/2C/2D on Hexagon v81:
  - Rebuilds Q8_0 and Q4_K 4B-4L prefill256_32k + instrumented Q8_0 profiler in parallel
  - Benchmarks chunk0, 4K, 8K, 16K, 32K prefill (tokens/s and TTFT) vs llama.cpp FP16-HMX
  - Prints updated per-kernel PMU breakdown at chunk0, 4K, and 16K
"""
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from profile_v81_kernels import instrument_source
import flagmega.codegen.cpp.build as b
from flagmega.serving.hexagon_backend import HexagonPart

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"


def main():
    tc = b.hexagon_v73_toolchain()
    q8_art = OUT / "art_4b4l_q8_0_prefill256_32k_v81"
    q4_art = OUT / "art_4b4l_q4_k_prefill256_32k_v81"
    prof_cpp = OUT / "prof_opt2_q8_0_prefill256.cpp"
    prof_names = instrument_source(q8_art / "generated_kernels.cpp", prof_cpp)

    targets = [
        (q8_art / "generated_kernels.cpp", OUT / "libopt2_q8_0_pf256.so"),
        (q4_art / "generated_kernels.cpp", OUT / "libopt2_q4_k_pf256.so"),
        (prof_cpp, OUT / "libopt2_prof_q8_0_pf256.so"),
    ]

    def build_one(t):
        src, so = t
        subprocess.run(list(tc.command(src, so)), check=True)
        return so

    with ThreadPoolExecutor(max_workers=3) as ex:
        built = list(ex.map(build_one, targets))

    stg = OUT / "stage_opt2_pf"
    package_and_sign(stg, [SKEL] + built, cat_name="opt2.cat")
    os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
    os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")

    # 1. Benchmark 4K, 8K, 16K, 32K prefill for Q8_0 and Q4_K
    llama_fp16 = {
        "Q8_0": {256: 15687, 4096: 15016, 8192: 14274, 16384: 12905},
        "Q4_K": {256: 14954, 4096: 15427, 8192: 14661, 16384: 13234},
    }
    for label, art, so_name in [
        ("Q8_0", q8_art, "libopt2_q8_0_pf256.so"),
        ("Q4_K", q4_art, "libopt2_q4_k_pf256.so"),
    ]:
        p = HexagonPart(0, art, str(stg / so_name))
        try:
            # Warmup chunk 0 (prepares weights & SiLU LUTs), then reset!
            toks = torch.arange(1, 257, dtype=torch.int64)
            p.run(toks, flags=1)
            p.reset()
            chunk_us = []
            for c in range(128):  # 128 * 256 = 32768 tokens
                p.run(toks, flags=(0 if c in (0, 15, 31, 63, 127) else 1))
                chunk_us.append(p.dsp_us)
            print(f"\n=== OPT #2 PREFILL [{label}] (4B-4L, chunk=256, 32K KV) ===", flush=True)
            for n_chunks, ctx in [(1, 256), (16, 4096), (32, 8192), (64, 16384), (128, 32768)]:
                tot_ms = sum(chunk_us[:n_chunks]) / 1000.0
                last_ms = chunk_us[n_chunks - 1] / 1000.0
                tps = ctx / (tot_ms / 1000.0)
                ref = llama_fp16[label].get(ctx)
                cmp_s = f" | vs llama FP16 ({ref}): {(tps/ref - 1)*100:+.1f}%" if ref else ""
                print(f"  ctx={ctx:5d}: TTFT={tot_ms:7.1f} ms | avg={tps:7.1f} tok/s | last_chunk={last_ms:6.2f} ms{cmp_s}", flush=True)
        finally:
            p.close()

    # 2. Per-kernel PMU profile at chunk0, 4K (chunk 15), 16K (chunk 63)
    p = HexagonPart(0, q8_art, str(stg / "libopt2_prof_q8_0_pf256.so"))
    try:
        toks = torch.arange(1, 257, dtype=torch.int64)
        p.run(toks, flags=1)
        p.reset()
        for c in range(64):
            res = p.run(toks, flags=0)
            if c in (0, 15, 63):
                dsp_us = p.dsp_us
                raw = dict(zip(p.results, res))["logits"].detach().cpu().numpy().tobytes()
                rows = []
                tot = 0
                for idx, nm in enumerate(prof_names):
                    us, calls, p0, p1, pcyc = struct.unpack_from("<IIIIQ", raw, idx * 24)
                    tot += us
                    rows.append((us, calls, pcyc, nm))
                rows.sort(reverse=True)
                print(f"\n=== OPT #2 PMU PROFILE Q8_0 chunk={c} (KV={(c+1)*256}) DSP={dsp_us/1000:.2f} ms (sum={tot/1000:.2f} ms) ===", flush=True)
                for us, calls, pcyc, nm in rows[:16]:
                    if us == 0:
                        continue
                    print(f"  {us/1000:6.2f} ms ({us/dsp_us*100:5.1f}%) | c={calls:2d} | {us/max(calls,1)/1000:5.2f} ms/c | {nm}", flush=True)
    finally:
        p.close()


if __name__ == "__main__":
    main()
