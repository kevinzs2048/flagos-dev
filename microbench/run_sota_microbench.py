import os, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from flagmega.runtime.device.hexagon import HexagonSession

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
TOOLS = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools\bin\hexagon-clang++.exe")
SDK = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
FTT_INC = Path(r"C:\Users\hj\FlagMega\src\flagmega\codegen\cpp\ftt\include")

def build_so(extra_flags=()):
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["HEXAGON_SDK_ROOT"] = str(SDK)
    os.environ["HEXAGON_TOOLS_ROOT"] = str(TOOLS.parent.parent)
    from flagmega.codegen.cpp.build import hexagon_v73_toolchain
    so = OUT / "libbench_sota_decode_v81.so"
    tc = hexagon_v73_toolchain()
    cmd = list(tc.command(OUT / "bench_sota_decode_v81.cpp", so))
    for f in extra_flags:
        cmd.insert(1, f)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"compile failed: {r.returncode}")
    return so

def run_bench(label="baseline", extra_flags=()):
    so = build_so(extra_flags)
    stg = OUT / "stage_sota_decode_v81"
    package_and_sign(stg, [SKEL, so], cat_name="fmsota.cat")
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "0"

    cases = [
        (0, "Q8_0 M=1  [8192x2048] (35B qkv)", 8192 * (2048 // 32) * 34, 1),
        (1, "Q4_K M=1  [9216x2560] (4B gate)", 9216 * (2560 // 256) * 144, 1),
        (2, "Q5_K M=1  [9216x2560] (4B q5k) ", 9216 * (2560 // 256) * 176, 1),
        (3, "Q6_K M=1  [9216x2560] (lm_head)", 9216 * (2560 // 256) * 210, 1),
        (4, "Q4_K pair [9216x2560] (4B g+u) ", 2 * 9216 * (2560 // 256) * 144, 1),
        (5, "Q8_0 pair [2048x2048] (35B sh) ", 2 * 2048 * (2048 // 32) * 34, 1),
        (6, "Q8_0 M=4  [8192x2048] (batch4) ", 8192 * (2048 // 32) * 34, 4),
        (7, "Q8_0 M=8  [8192x2048] (batch8) ", 8192 * (2048 // 32) * 34, 8),
        (8, "Q4_K M=4  [9216x2560] (batch4) ", 9216 * (2560 // 256) * 144, 4),
        (9, "Q4_K M=8  [9216x2560] (batch8) ", 9216 * (2560 // 256) * 144, 8),
        (10,"Q5_K M=4  [9216x2560] (batch4) ", 9216 * (2560 // 256) * 176, 4),
        (11,"Q6_K M=4  [9216x2560] (batch4) ", 9216 * (2560 // 256) * 210, 4),
        (12,"Q4_K pM=4 [9216x2560] (g+u b4) ", 2 * 9216 * (2560 // 256) * 144, 4),
        (13,"HMX  Q4_K M=4 [9216x2560]      ", 9216 * (2560 // 256) * 144, 4),
        (14,"HMX  Q4_K M=8 [9216x2560]      ", 9216 * (2560 // 256) * 144, 8),
        (15,"HMX  Q6_K M=4 [9216x2560]      ", 9216 * (2560 // 256) * 210, 4),
        (16,"HMX  Q8_0 M=4 [8192x2048]      ", 8192 * (2048 // 32) * 34, 4),
        (17,"HMX  Q8_0 M=8 [8192x2048]      ", 8192 * (2048 // 32) * 34, 8),
        (18,"HMX  Q4_K GLU M=4 [9216x2560]  ", 2 * 9216 * (2560 // 256) * 144, 4),
        (19,"HMX  Q6_K M=8 [9216x2560]      ", 9216 * (2560 // 256) * 210, 8),
        (20,"HMX  Q5_K M=4 [9216x2560]      ", 9216 * (2560 // 256) * 176, 4),
        (21,"HMX  Q5_K M=8 [9216x2560]      ", 9216 * (2560 // 256) * 176, 8),
    ]
    print(f"=== SOTA Decode Microbenchmark ({label}) ===", flush=True)
    for mode, name, nbytes, m in cases:
        sess = HexagonSession(str(stg / so.name), session=0)
        try:
            b_st = sess.allocate(128)
            b_x = sess.allocate(8 * 2560 * 4)
            b_w0 = sess.allocate(24 * 1024 * 1024)
            b_w1 = sess.allocate(24 * 1024 * 1024)
            b_o0 = sess.allocate(8 * 9216 * 4)
            b_o1 = sess.allocate(8 * 9216 * 4)
            st = np.frombuffer((ctypes.c_uint8 * 128).from_address(b_st.address), dtype=np.uint64)
            x_arr = np.frombuffer((ctypes.c_uint8 * b_x.nbytes).from_address(b_x.address), dtype=np.float32)
            w0_arr = np.frombuffer((ctypes.c_uint8 * b_w0.nbytes).from_address(b_w0.address), dtype=np.uint8)
            w1_arr = np.frombuffer((ctypes.c_uint8 * b_w1.nbytes).from_address(b_w1.address), dtype=np.uint8)
            x_arr[:] = 0.01
            w0_arr[:] = 0x33
            w1_arr[:] = 0x33
            reps = 20
            st[0] = mode
            st[1] = reps
            for b in (b_w0, b_w1, b_o0, b_o1):
                sess.set_host_access(b, False)
            status, dsp_us, host_us = sess.launch([(b_st, 0), (b_x, 0), (b_w0, 0), (b_w1, 0), (b_o0, 0), (b_o1, 0)], 0)
            ok = int(st[2])
            min_us = int(st[3])
            avg_us = float(st[4]) / reps
            gbps_avg = (nbytes / 1e9) / (avg_us / 1e6)
            gbps_min = (nbytes / 1e9) / (min_us / 1e6)
            extra = f" | {avg_us/m:5.1f} us/tok ({m}x eff)" if m > 1 else ""
            print(f"  {name}: ok={ok} | avg={avg_us:6.1f} us ({gbps_avg:6.2f} GB/s) | min={min_us:5d} us ({gbps_min:6.2f} GB/s){extra}", flush=True)
        finally:
            sess.close()

import ctypes
if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    flags = tuple(sys.argv[2:])
    run_bench(label, flags)
