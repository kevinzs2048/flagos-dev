"""Per-kernel DSP profiler for 4L Qwen3.6-35B-A3B (Decode + Prefill 256) on Hexagon v81.

Instruments temporary copies of dec_p0/dec_p1/pf256_p0/pf256_p1 generated_kernels.cpp with
HAP_perf_get_time_us() into ftt_kernel_profile[1024] + g_moe_hmx_stats + entry overhead,
links lib35b_prof.so in parallel, and dumps exact per-kernel and per-category microsecond tables.
"""
import json
import os
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
WORK = OUT / "art_35b_4l"
PROF = WORK / "prof_src"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
PROF_SO = WORK / "lib35b_prof.so"
SLOTS_JSON = PROF / "prof_slots.json"


def instrument_sources():
    PROF.mkdir(parents=True, exist_ok=True)
    names = ["dec_p0", "dec_p1", "pf256_p0", "pf256_p1"]
    slots = {}
    next_slot = 0
    out_sources = []

    for prog_idx, name in enumerate(names):
        src = (WORK / name / "generated_kernels.cpp").read_text(encoding="utf-8")
        lines = src.splitlines()
        out = []
        # Include HAP_perf.h + extern ftt_kernel_profile right after <cstdint>
        injected_hdr = False
        i = 0
        while i < len(lines):
            line = lines[i]
            if not injected_hdr and "#include <cstdint>" in line:
                out.append(line)
                out.append('#include "HAP_perf.h"')
                out.append('extern "C" unsigned long long ftt_kernel_profile[1024];')
                injected_hdr = True
                i += 1
                continue

            # Instrument `// tir.call <label>` followed by `_flagmega_...(...);` or `if (...) { _flagmega_...(...); }`
            m = re.match(r"^\s*// tir\.call\s+(.+)$", line)
            if m and not m.group(1).strip().endswith("-> @decode_linear_0") and "-> @" not in m.group(1):
                label = m.group(1).strip()
                out.append(line)
                i += 1
                if i < len(lines):
                    nxt = lines[i]
                    if nxt.strip().startswith("if (") and nxt.rstrip().endswith("{"):
                        # Find matching closing brace for `if (...) { call(); }`
                        block = [nxt]
                        i += 1
                        while i < len(lines) and lines[i].strip() != "}":
                            block.append(lines[i])
                            i += 1
                        if i < len(lines):
                            block.append(lines[i])
                            i += 1
                        slot = next_slot
                        next_slot += 1
                        slots[str(slot)] = {"prog": name, "label": label}
                        out.append(f"    {{ const unsigned long long _pt0 = HAP_perf_get_time_us();")
                        out.extend(block)
                        out.append(f"      ftt_kernel_profile[{slot}] += HAP_perf_get_time_us() - _pt0; }}")
                        continue
                    elif nxt.strip().startswith("_flagmega_") or (nxt.strip().startswith("if (") and "_flagmega_" in nxt):
                        slot = next_slot
                        next_slot += 1
                        slots[str(slot)] = {"prog": name, "label": label}
                        out.append(f"    {{ const unsigned long long _pt0 = HAP_perf_get_time_us();")
                        out.append(nxt)
                        out.append(f"      ftt_kernel_profile[{slot}] += HAP_perf_get_time_us() - _pt0; }}")
                        i += 1
                        continue
                continue

            # Instrument cache flush / launch / vtcm release inside hexagon_forward_buffers
            if "if (status == 0) qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);" in line:
                out.append(f"    {{ const unsigned long long _pt0 = HAP_perf_get_time_us();")
                out.append(line)
                out.append(f"      ftt_kernel_profile[{910 + prog_idx}] += HAP_perf_get_time_us() - _pt0; }}")
                i += 1
                continue
            if "if (status == 0) status = flagmega_launch(arguments, nullptr);" in line:
                out.append(f"    {{ const unsigned long long _pt0 = HAP_perf_get_time_us();")
                out.append(line)
                out.append(f"      ftt_kernel_profile[{920 + prog_idx}] += HAP_perf_get_time_us() - _pt0; }}")
                if name == "pf256_p1":
                    out.append("    ftt_kernel_profile[900] += ftt::hexagon::g_moe_hmx_stats.vtcm_us;")
                    out.append("    ftt_kernel_profile[902] += ftt::hexagon::g_moe_hmx_stats.pack_gu_us;")
                    out.append("    ftt_kernel_profile[903] += ftt::hexagon::g_moe_hmx_stats.gu_us;")
                    out.append("    ftt_kernel_profile[904] += ftt::hexagon::g_moe_hmx_stats.init_us;")
                    out.append("    ftt_kernel_profile[905] += ftt::hexagon::g_moe_hmx_stats.pack_dn_us;")
                    out.append("    ftt_kernel_profile[906] += ftt::hexagon::g_moe_hmx_stats.dn_us;")
                    out.append("    ftt::hexagon::g_moe_hmx_stats = {};")
                i += 1
                continue
            if "ftt::hexagon::q8_0_vtcm_release();" in line:
                out.append(f"    {{ const unsigned long long _pt0 = HAP_perf_get_time_us();")
                out.append(line)
                out.append(f"      ftt_kernel_profile[{930 + prog_idx}] += HAP_perf_get_time_us() - _pt0; }}")
                i += 1
                continue
            if line.strip() == "qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);":
                out.append(f"    {{ const unsigned long long _pt0 = HAP_perf_get_time_us();")
                out.append(line)
                out.append(f"      ftt_kernel_profile[{940 + prog_idx}] += HAP_perf_get_time_us() - _pt0; }}")
                i += 1
                continue

            out.append(line)
            i += 1

        dst = PROF / f"{name}.cpp"
        dst.write_text("\n".join(out) + "\n", encoding="utf-8")
        out_sources.append(dst)
        print(f"Instrumented {name} -> {dst} (total slots so far: {next_slot})", flush=True)

    SLOTS_JSON.write_text(json.dumps(slots, indent=2), encoding="utf-8")
    return out_sources


def compile_prof():
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    sources = instrument_sources()
    t0 = time.perf_counter()
    build_hexagon_program_library(sources, PROF_SO)
    print(f"Built {PROF_SO} ({PROF_SO.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def categorize(label: str) -> str:
    l = label.lower()
    if "routed_experts" in l:
        return "moe_routed_experts"
    if "shared_gate_up" in l:
        return "moe_shared_gate_up"
    if "shared_down" in l:
        return "moe_shared_down"
    if "gdn_recurrent" in l or "gdn_chunk" in l or "delta_rule" in l:
        return "gdn_delta_rule"
    if "conv1d" in l or "depthwise" in l:
        return "gdn_conv1d"
    if "in_proj_qkv" in l or "qkv" in l:
        return "proj_qkv"
    if "in_proj_z" in l or "in_proj_a" in l or "in_proj_b" in l:
        return "proj_gdn_gates_z"
    if "out_proj" in l or "o_proj" in l:
        return "proj_out"
    if "q_proj" in l or "k_proj" in l or "v_proj" in l:
        return "attn_qkv_proj"
    if "paged_attention" in l or "attention" in l:
        return "attn_core"
    if "lm_head" in l:
        return "lm_head"
    if "embedding" in l:
        return "embedding"
    if "norm" in l or "rms" in l:
        return "norm_rms"
    if "rope" in l or "rotary" in l:
        return "rope"
    if "add" in l or "residual" in l or "output" in l:
        return "elementwise_add"
    return "other"


def run_prof():
    import torch
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    stg = OUT / "stage_35b_prof"
    package_and_sign(stg, [SKEL, PROF_SO], cat_name="fm35bprof.cat")
    os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
    os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    staged_so = str(stg / PROF_SO.name)
    slots = json.loads(SLOTS_JSON.read_text(encoding="utf-8"))

    backend = HexagonPipelineBackend(
        [WORK / "dec_p0", WORK / "dec_p1"],
        prefill=[WORK / "pf256_p0", WORK / "pf256_p1"],
        session_groups=[(staged_so, [0, 1])],
    )
    try:
        sess = backend._decode_runs[0][0].session
        dec_parts = backend._decode_runs[0]
        pf_parts = backend._prefill_runs[256][0]

        def run_chain_prof(parts, first_tensor, flags=0):
            parts[0].views[parts[0].first_name].copy_(first_tensor.reshape(parts[0].views[parts[0].first_name].shape))
            segs = [(p.arguments, p.program | (int(flags) << 16)) for p in parts]
            st, dsp_us, host_us, raw = sess.launch_chain_reply(segs, 16 + 1024 * 8)
            assert st == 0, f"status={st}"
            table = struct.unpack("<1024Q", raw[16:])
            return dsp_us, host_us, table

        # --- DECODE PROFILE (warmup 5, measure 16 tokens) ---
        backend.reset()
        for t in range(5):
            run_chain_prof(dec_parts, torch.tensor([t + 1], dtype=torch.int32), flags=2)
        dec_sum = [0] * 1024
        dec_dsp = []
        N_DEC = 16
        for t in range(N_DEC):
            du, hu, tbl = run_chain_prof(dec_parts, torch.tensor([t + 10], dtype=torch.int32), flags=2)
            dec_dsp.append(du)
            for k in range(1024):
                dec_sum[k] += tbl[k]

        print(f"\n================ DECODE PROFILE (avg over {N_DEC} toks, DSP avg={sum(dec_dsp)/N_DEC:.1f} us, min={min(dec_dsp)} us) ================")
        cat_us = defaultdict(float)
        rows = []
        for s_id, meta in slots.items():
            idx = int(s_id)
            if meta["prog"].startswith("dec_") and dec_sum[idx] > 0:
                avg = dec_sum[idx] / N_DEC
                cat = categorize(meta["label"])
                cat_us[cat] += avg
                rows.append((avg, meta["prog"], cat, meta["label"]))
        print("-- Entry overhead (per token avg us) --")
        for pi, pname in enumerate(["dec_p0", "dec_p1"]):
            print(f"  {pname}: flush_in={dec_sum[910+pi]/N_DEC:.1f} | launch={dec_sum[920+pi]/N_DEC:.1f} | vtcm_rel={dec_sum[930+pi]/N_DEC:.1f} | flush_out={dec_sum[940+pi]/N_DEC:.1f}")
        print("-- By Category (us / %) --")
        tot_dec = sum(dec_dsp) / N_DEC
        for cat, us in sorted(cat_us.items(), key=lambda x: -x[1]):
            print(f"  {cat:22s}: {us:7.1f} us ({100*us/tot_dec:5.1f}%)")
        print("-- Top 25 Decode Kernels --")
        for avg, prog, cat, lbl in sorted(rows, key=lambda x: -x[0])[:25]:
            print(f"  {avg:7.1f} us | {prog:6s} | {cat:18s} | {lbl}")

        # --- PREFILL 256 PROFILE (warmup 1, measure 3 calls) ---
        backend.reset()
        toks = torch.tensor([(i % 1000) + 1 for i in range(256)], dtype=torch.int32)
        run_chain_prof(pf_parts, toks, flags=2)
        pf_sum = [0] * 1024
        pf_dsp = []
        N_PF = 3
        for _ in range(N_PF):
            backend.reset()
            du, hu, tbl = run_chain_prof(pf_parts, toks, flags=2)
            pf_dsp.append(du)
            for k in range(1024):
                pf_sum[k] += tbl[k]

        print(f"\n================ PREFILL 256 PROFILE (avg over {N_PF} calls, DSP avg={sum(pf_dsp)/N_PF:.1f} us = {sum(pf_dsp)/N_PF/1000:.2f} ms) ================")
        cat_us = defaultdict(float)
        rows = []
        for s_id, meta in slots.items():
            idx = int(s_id)
            if meta["prog"].startswith("pf256_") and pf_sum[idx] > 0:
                avg = pf_sum[idx] / N_PF
                cat = categorize(meta["label"])
                cat_us[cat] += avg
                rows.append((avg, meta["prog"], cat, meta["label"]))
        print("-- Entry overhead (per call avg us) --")
        for pi, pname in enumerate(["pf256_p0", "pf256_p1"], start=2):
            print(f"  {pname}: flush_in={pf_sum[910+pi]/N_PF:.1f} | launch={pf_sum[920+pi]/N_PF:.1f} | vtcm_rel={pf_sum[930+pi]/N_PF:.1f} | flush_out={pf_sum[940+pi]/N_PF:.1f}")
        print("-- MoE HMX Internal Breakdown (total 4L per call avg us) --")
        moe_hmx_sum = (pf_sum[900] + pf_sum[902] + pf_sum[903] + pf_sum[904] + pf_sum[905] + pf_sum[906]) / N_PF
        print(
            f"  vtcm={pf_sum[900]/N_PF:.1f} | pack_gu={pf_sum[902]/N_PF:.1f} | gu={pf_sum[903]/N_PF:.1f} | "
            f"init={pf_sum[904]/N_PF:.1f} | pack_dn={pf_sum[905]/N_PF:.1f} | dn={pf_sum[906]/N_PF:.1f} | "
            f"hmx_sub_sum={moe_hmx_sum:.1f}"
        )
        print("-- By Category (us / %) --")
        tot_pf = sum(pf_dsp) / N_PF
        for cat, us in sorted(cat_us.items(), key=lambda x: -x[1]):
            print(f"  {cat:22s}: {us:8.1f} us ({100*us/tot_pf:5.1f}%)")
        print("-- Top 25 Prefill Kernels --")
        for avg, prog, cat, lbl in sorted(rows, key=lambda x: -x[0])[:25]:
            print(f"  {avg:8.1f} us | {prog:8s} | {cat:18s} | {lbl}")
    finally:
        backend.close()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("compile", "all"):
        compile_prof()
    if mode in ("run", "all"):
        run_prof()
