"""Microsecond-exact per-kernel profiler for Qwen3-1.7B pf256 and Qwen3.5-4B pf256 on Hexagon v81.
Instruments every tir.call inside decode_attention_0 / decode_linear_0 into a scratch .so and
reads back exact accumulated microseconds per op across all layers!
"""
import ctypes, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from flagmega.codegen.cpp.build import hexagon_v73_toolchain
from flagmega.serving.hexagon_backend import HexagonPart

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"


def profile_part(art_dir: Path, label: str, n_slots: int = 32):
    src = (art_dir / "generated_kernels.cpp").read_text(encoding="utf-8")
    # Find all // tir.call ... lines inside _flagmega_function_decode_... and flagmega_main
    # Group by family/op name (the comment after '-> ')
    lines = src.splitlines()
    op_names = []
    op_to_id = {}
    out_lines = [
        "#include \"HAP_perf.h\"",
        "static unsigned long long g_prof_us[64];",
        "static unsigned long long g_prof_cnt[64];",
    ]
    in_fn = False
    for i, ln in enumerate(lines):
        if ln.startswith("static FTT_DEVICE void _flagmega_function_decode_") or ln.startswith("static FTT_DEVICE void flagmega_main("):
            in_fn = True
        if in_fn and ln.strip().startswith("// tir.call "):
            m = re.search(r"// tir\.call\s+(\S+)\s+->\s+(\S+)", ln)
            if m:
                call_id, family = m.group(1), m.group(2)
                # Simplify op bucket: e.g. q_packed, k_packed, v, qkv_rope, partial, combine, o_proj, mlp_gate_up, mlp_down, add, norm_stats, norm_apply, gdn_conv, gdn_rec, in_proj_qkv, in_proj_z, out_proj, logits
                short = call_id
                for pat in ("input_norm", "post_norm", "output_norm_stats", "attention_residual", "attention_output",
                            "mlp_gate_up", "mlp_down", "qkv_rope_with_cache", "partial", "in_proj_qkv", "in_proj_z",
                            "convolution", "recurrent", "out_proj", "logits", "next_token", "embedding", "rotary"):
                    if pat in call_id:
                        short = f"{pat} ({family})"
                        break
                else:
                    if call_id.endswith("_q.packed"): short = f"q_proj ({family})"
                    elif call_id.endswith("_k.packed"): short = f"k_proj ({family})"
                    elif call_id.endswith("_v"): short = f"v_proj ({family})"
                    elif call_id.endswith("_output.vectorized.compute"): short = f"mlp_residual ({family})"
                    else: short = f"{family}"
                if short not in op_to_id and len(op_names) < 60:
                    op_to_id[short] = len(op_names)
                    op_names.append(short)
                oid = op_to_id.get(short, 60)
                out_lines.append(ln)
                # Next line is the actual call (possibly prefixed with if (...))
                continue
        # Detect if previous line was // tir.call
        if in_fn and i > 0 and lines[i - 1].strip().startswith("// tir.call "):
            m = re.search(r"// tir\.call\s+(\S+)\s+->\s+(\S+)", lines[i - 1])
            if m:
                call_id, family = m.group(1), m.group(2)
                short = call_id
                for pat in ("input_norm", "post_norm", "output_norm_stats", "attention_residual", "attention_output",
                            "mlp_gate_up", "mlp_down", "qkv_rope_with_cache", "partial", "in_proj_qkv", "in_proj_z",
                            "convolution", "recurrent", "out_proj", "logits", "next_token", "embedding", "rotary"):
                    if pat in call_id:
                        short = f"{pat} ({family})"
                        break
                else:
                    if call_id.endswith("_q.packed"): short = f"q_proj ({family})"
                    elif call_id.endswith("_k.packed"): short = f"k_proj ({family})"
                    elif call_id.endswith("_v"): short = f"v_proj ({family})"
                    elif call_id.endswith("_output.vectorized.compute"): short = f"mlp_residual ({family})"
                    else: short = f"{family}"
                oid = op_to_id.get(short, 60)
                if ln.strip().startswith("if (") and ln.strip().endswith("{"):
                    out_lines.append(ln)
                    continue
                out_lines.append(f"{{ const unsigned long long _pt0 = HAP_perf_get_time_us(); {ln} g_prof_us[{oid}] += HAP_perf_get_time_us() - _pt0; g_prof_cnt[{oid}] += 1; }}")
                continue
        # Reset counters at start of flagmega_launch and dump into first float output (or hidden/logits) at end!
        if "if (status == 0) status = flagmega_launch(arguments, nullptr);" in ln:
            out_lines.append("    for (int _pi = 0; _pi < 64; ++_pi) { g_prof_us[_pi] = 0; g_prof_cnt[_pi] = 0; }")
            out_lines.append(ln)
            out_lines.append("    if (status == 0) { float *_pout = reinterpret_cast<float *>(arguments[PROF_OUT_IDX]); for (int _pi = 0; _pi < 64; ++_pi) { _pout[_pi] = float(g_prof_us[_pi]); _pout[64 + _pi] = float(g_prof_cnt[_pi]); } }")
            continue
        out_lines.append(ln)

    # Determine PROF_OUT_IDX from artifact.json (first result in signature)
    import json
    man = json.loads((art_dir / "artifact.json").read_text())
    sig = man["codegen"]["runtime_binding"]["signature"]
    # Results are after inputs (gdn_state, paged_state, last_row...) — find 'logits' or 'hidden' output
    out_idx = sig.index("logits") if "logits" in sig else len(sig) - 1
    for cand in ("logits", "layer_15_0", "layer_27_0"):
        if cand in sig:
            out_idx = sig.index(cand)
            break
    # Better: use HexagonPart logic — outputs start after refs + inputs
    for idx, name in enumerate(sig):
        if name.startswith("layer_") or name == "logits":
            out_idx = idx
            break
    code = "\n".join(out_lines).replace("PROF_OUT_IDX", str(out_idx))
    prof_cpp = OUT / f"prof_{label}.cpp"
    prof_so = OUT / f"libprof_{label}.so"
    prof_cpp.write_text(code, encoding="utf-8")

    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["HEXAGON_SDK_ROOT"] = r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0"
    os.environ["HEXAGON_TOOLS_ROOT"] = r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools"
    tc = hexagon_v73_toolchain()
    cmd = list(tc.command(prof_cpp, prof_so))
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit(f"compile failed for {label}")
    print(f"Compiled {prof_so.name} in {time.perf_counter()-t0:.1f}s (out_idx={out_idx}, {sig[out_idx]})", flush=True)

    stg = OUT / f"stage_prof_{label}"
    package_and_sign(stg, [SKEL, prof_so], cat_name=f"fmpr{label[:4]}.cat")
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "0"

    part = HexagonPart(0, art_dir, str(stg / prof_so.name))
    try:
        toks = torch.tensor(([785, 29382, 34475, 429, 264, 11136, 429, 1084] * 32), dtype=torch.int32)
        part.run(toks)  # warmup + prepare
        part.reset()
        outs = part.run(toks)
        arr = outs[0].detach().cpu().float().numpy().reshape(-1)
        tot = part.dsp_us / 1000.0
        print(f"\n=== PER-OP PROFILE: {label} (total DSP = {tot:.2f} ms) ===", flush=True)
        rows = []
        sum_us = 0.0
        for oid, name in enumerate(op_names):
            us = float(arr[oid])
            cnt = int(arr[64 + oid])
            if cnt > 0:
                rows.append((us, cnt, name))
                sum_us += us
        rows.sort(reverse=True)
        for us, cnt, name in rows:
            print(f"  {name:42s}: {us/1000:6.2f} ms ({100*us/(tot*1000):5.1f}%) | {cnt:3d} calls ({us/cnt:6.1f} us/call)", flush=True)
        print(f"  {'[ACCOUNTED SUM]':42s}: {sum_us/1000:6.2f} ms ({100*sum_us/(tot*1000):5.1f}%) | unacc={(tot*1000-sum_us)/1000:.2f} ms", flush=True)
    finally:
        part.close()


if __name__ == "__main__":
    key = sys.argv[1]
    if key == "1.7b":
        profile_part(OUT / "art_qwen3_1p7b_mtp" / "pf256_p0", "1p7b_pf256")
    elif key == "4b":
        profile_part(OUT / "art_qwen35_4b_mtp" / "pf256_p0", "4b_p0_pf256")
