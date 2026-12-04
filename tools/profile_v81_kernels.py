"""Qualcomm Hexagon v81 Hardware PMU + Per-Kernel Profiler for FlagMega!
Auto-instruments every `// tir.call` kernel inside generated_kernels.cpp with:
  - Wall DSP microseconds (HAP_perf_get_time_us)
  - Core processor cycles (HAP_perf_get_pcycles)
  - QuRT PMU hardware counters (qurt_pmu.h): committed packets, L2 misses, HVX/coprocessor stalls
Writes the exact per-kernel profile table into the trailing unused space of `logits` (or a dedicated dump)
and prints a sorted hotspot breakdown for BOTH Prefill (chunk0 / 4K / 16K) and Decode (Q8_0 & Q4_K).
"""
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
import flagmega.codegen.cpp.build as b
from flagmega.serving.hexagon_backend import HexagonPart

OUT_ROOT = Path(r"C:\Users\hj\fm-v81")
SKEL_SO = OUT_ROOT / "libhexagon_buffer_runner_skel.so"


def instrument_source(src_path: Path, dst_path: Path) -> list[str]:
    lines = src_path.read_text(encoding="utf-8").splitlines()
    # Collect every kernel call site right after `// tir.call <label>` (excluding @decode_linear_0/@decode_attention_1 wrappers)
    names: list[str] = []
    out_lines: list[str] = []
    prof_header = """
#include "HAP_perf.h"
#include <qurt_pmu.h>
struct _fm_kprof_t {
    uint32_t us;
    uint32_t calls;
    uint32_t pmu0;
    uint32_t pmu1;
    uint64_t pcycles;
};
static _fm_kprof_t _fm_kprof[48];
static int _fm_pmu_inited = 0;
static inline void _fm_prof_reset() {
    __builtin_memset(_fm_kprof, 0, sizeof(_fm_kprof));
    if (!_fm_pmu_inited) {
        // PMU events (Hexagon v66+ standard event IDs):
        // 0x03 = committed packets, 0x06 = HVX/coproc stall cycles (or L2 cache misses 0x52)
        qurt_pmu_enable(0);
        qurt_pmu_set(QURT_PMUEVTCFG, (0x03u) | (0x52u << 8));
        qurt_pmu_set(QURT_PMUCFG, 0x000000FFu); // count across all HW threads
        qurt_pmu_enable(1);
        _fm_pmu_inited = 1;
    }
}
"""
    inserted_header = False
    inserted_copy = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if not inserted_header and "#include <ftt/arch/hexagon/pool.h>" in line:
            out_lines.append(line)
            out_lines.append(prof_header)
            inserted_header = True
            i += 1
            continue

        if "flagmega_main(" in line and "extern \"C\" int flagmega_launch" not in line and i > 4000 and "reinterpret_cast" in lines[i + 1]:
            out_lines.append("    _fm_prof_reset();")
            out_lines.append(line)
            i += 1
            continue

        if (not inserted_copy) and line.strip() == "return 0;" and i > 4000 and any("flagmega_launch" in lines[k] for k in range(max(0, i - 30), i)):
            logits_idx = 9 if "reinterpret_cast<int *>(arguments[8])" in "\n".join(lines[max(0, i-25):i]) else 8
            out_lines.append(f"    __builtin_memcpy(arguments[{logits_idx}], _fm_kprof, sizeof(_fm_kprof));")
            out_lines.append(line)
            inserted_copy = True
            i += 1
            continue

        m = re.match(r"\s*// tir\.call\s+(\S+)\s*->\s*(.+)", line)
        if m and not m.group(2).startswith("@"):
            label = f"{m.group(1)} [{m.group(2).strip()}]"
            # Find the actual function call line within next 3 lines
            out_lines.append(line)
            found = False
            for j in range(1, 4):
                if i + j < len(lines) and "_flagmega_" in lines[i + j] and ");" in lines[i + j]:
                    idx = len(names)
                    names.append(label)
                    for k in range(1, j):
                        out_lines.append(lines[i + k])
                    call_line = lines[i + j]
                    out_lines.append(f"    {{ uint64_t _t0 = HAP_perf_get_time_us(), _c0 = HAP_perf_get_pcycles(); uint32_t _p0 = qurt_pmu_get(QURT_PMUCNT0), _p1 = qurt_pmu_get(QURT_PMUCNT1);")
                    out_lines.append(call_line)
                    out_lines.append(f"      _fm_kprof[{idx}].us += HAP_perf_get_time_us() - _t0; _fm_kprof[{idx}].pcycles += HAP_perf_get_pcycles() - _c0; _fm_kprof[{idx}].calls += 1; _fm_kprof[{idx}].pmu0 += (uint32_t)(qurt_pmu_get(QURT_PMUCNT0) - _p0); _fm_kprof[{idx}].pmu1 += (uint32_t)(qurt_pmu_get(QURT_PMUCNT1) - _p1); }}")
                    i += j + 1
                    found = True
                    break
            if not found:
                i += 1
            continue

        out_lines.append(line)
        i += 1

    dst_path.write_bytes(("\n".join(out_lines) + "\n").encode("utf-8"))
    return names


def build_prof_so(art_name: str, extra_flags=None):
    art = OUT_ROOT / art_name
    prof_cpp = OUT_ROOT / f"prof_{art_name}.cpp"
    prof_so = OUT_ROOT / f"libprof_{art_name}.so"
    names = instrument_source(art / "generated_kernels.cpp", prof_cpp)
    tc = b.hexagon_v73_toolchain()
    cmd = list(tc.command(prof_cpp, prof_so)) + (extra_flags or [])
    subprocess.run(cmd, check=True)
    return art_name, prof_so, names


def run_prof(art_name: str, prof_so: Path, names: list[str], is_prefill: bool):
    art = OUT_ROOT / art_name
    stage = OUT_ROOT / f"stage_prof_{art_name}"
    package_and_sign(stage, [SKEL_SO, prof_so], cat_name=f"prof_{art_name[:12]}.cat")
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stage};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT_ROOT / "flagmega_hexagon_host.dll")

    part = HexagonPart(0, art, str(stage / prof_so.name))
    try:
        toks = torch.arange(1, 257, dtype=torch.int64) if is_prefill else torch.tensor([1], dtype=torch.int64)
        for _ in range(2 if is_prefill else 5):
            part.run(toks)
        if is_prefill:
            part.reset()
            checkpoints = [(1, "chunk0 (256 tok)"), (16, "chunk15 (4K KV)"), (64, "chunk63 (16K KV)")]
            for c in range(1, 65):
                want = [lbl for idx, lbl in checkpoints if idx == c]
                res = part.run(toks)
                if want:
                    raw = dict(zip(part.results, res))["logits"].detach().cpu().numpy().tobytes()
                    print(f"\n================ PROFILE {art_name} @ {want[0]} (total DSP = {part.dsp_us/1000:.2f} ms) ================", flush=True)
                    dump_table(names, raw, part.dsp_us)
        else:
            res = part.run(toks)
            raw = dict(zip(part.results, res))["logits"].detach().cpu().numpy().tobytes()
            print(f"\n================ PROFILE {art_name} DECODE (total DSP = {part.dsp_us/1000:.3f} ms) ================", flush=True)
            dump_table(names, raw, part.dsp_us)
    finally:
        part.close()


def dump_table(names: list[str], raw: bytes, total_us: float):
    rows = []
    sum_us = 0
    for idx, name in enumerate(names):
        us, calls, pmu0, pmu1, pcyc = struct.unpack_from("<IIIIQ", raw, idx * 24)
        sum_us += us
        rows.append((us, pcyc, calls, pmu0, pmu1, name))
    rows.sort(key=lambda x: -x[0])
    print(f"  {'Kernel':58s} | {'Calls':>5s} | {'Time(ms)':>8s} | {'%':>5s} | {'Mcyc':>7s} | {'PKT/cyc':>7s} | {'L2miss':>8s}")
    print("  " + "-" * 116)
    for us, pcyc, calls, pmu0, pmu1, name in rows[:22]:
        if us == 0:
            continue
        pct = 100.0 * us / max(total_us, 1.0)
        pkt_cyc = (pmu0 / pcyc) if pcyc > 0 else 0.0
        print(f"  {name[:58]:58s} | {calls:5d} | {us/1000:8.3f} | {pct:5.1f} | {pcyc/1e6:7.2f} | {pkt_cyc:7.2f} | {pmu1:8d}")
    print(f"  {'SUM OF INSTRUMENTED KERNELS':58s} | {'':>5s} | {sum_us/1000:8.3f} | {100.0*sum_us/max(total_us,1.0):5.1f}% | (total DSP={total_us/1000:.3f} ms)", flush=True)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = []
    if mode in ("all", "prefill"):
        jobs += [("art_4b4l_q8_0_prefill256_32k_v81", True), ("art_4b4l_q4_k_prefill256_32k_v81", True)]
    if mode in ("all", "decode"):
        jobs += [("art_4b4l_q8_0_v81", False), ("art_4b4l_q4_k_v81", False)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        built = list(ex.map(lambda j: (build_prof_so(j[0]), j[1]), jobs))
    for (name, so, klist), is_pf in built:
        run_prof(name, so, klist, is_pf)
