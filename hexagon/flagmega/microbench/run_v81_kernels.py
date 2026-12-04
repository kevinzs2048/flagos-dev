import os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from flagmega.runtime.device.hexagon import HexagonSession

OUT = Path(r"C:\Users\hj\fm-v81")
SRC = OUT / "bench_v81_kernels.cpp"
SO = OUT / "libbench_v81_kernels.so"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SDK = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
TOOLS = SDK / r"tools\HEXAGON_Tools\21.0.04\Tools"
INC = Path(r"C:\Users\hj\FlagMega\src\flagmega\codegen\cpp\ftt\include")

cmd = [
    str(TOOLS / r"bin\hexagon-clang++.exe"),
    "-mv81", "-mhvx", "-mhvx-length=128B", "-mhvx-ieee-fp", "-G0",
    "-DFTT_HEXAGON_FASTRPC", "-DFTT_ARCH_HEXAGON", "-DFTT_HEXAGON_NATIVE_HMX=1",
    "-DFTT_POOL_PARTS=8", "-mhmx", "-Drestrict=__restrict",
    "-fno-exceptions", "-fno-rtti", "-std=c++20", "-O3", "-fPIC", "-shared",
    f"-I{SDK / 'incs'}", f"-I{SDK / 'incs' / 'stddef'}",
    f"-I{SDK / 'rtos' / 'qurt' / 'computev81' / 'include' / 'qurt'}",
    f"-I{INC}",
    str(SRC), "-o", str(SO),
    "-nostdlib", str(TOOLS / r"target\hexagon\lib\v81\G0\pic\libgcc.a"), "-Wl,-Bsymbolic",
]
t0 = time.perf_counter()
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:
    print("COMPILE FAILED:\n", r.stderr)
    sys.exit(1)
print(f"Compiled {SO.name} in {time.perf_counter()-t0:.1f}s")

stg = OUT / "stage_bench_v81_kernels"
package_and_sign(stg, [SKEL, SO], cat_name="fmbkv81.cat")
os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")

sess = HexagonSession(str(stg / SO.name), session=0)
try:
    b_res = sess.allocate(32 * 8)
    b_w   = sess.allocate(8192 * (2048 // 256) * 144)  # 9.44 MB
    b_x   = sess.allocate(256 * 2048 * 4)
    b_r   = sess.allocate(256 * 2048 * 4)
    b_oa  = sess.allocate(256 * 256 * 4)
    b_ob  = sess.allocate(256 * 256 * 4)

    rng = np.random.default_rng(42)
    b_w.tensor().numpy()[:] = rng.integers(0, 256, size=b_w.nbytes, dtype=np.uint8)
    # Put valid finite FP16 scales in headers (offsets 4096..4224 of each 4608B unit)
    w_u16 = b_w.tensor().numpy().view(np.uint16)
    for u in range(b_w.nbytes // 4608):
        off = (u * 4608 + 4096) // 2
        w_u16[off:off+64] = np.float16(0.05).view(np.uint16)
    b_x.tensor().numpy().view(np.float32)[:] = rng.standard_normal(256 * 2048).astype(np.float32) * 0.5
    b_r.tensor().numpy().view(np.float32)[:] = rng.standard_normal(256 * 2048).astype(np.float32) * 0.1

    st, dsp_us, host_us = sess.launch([(b_res, 0), (b_w, 0), (b_x, 0), (b_r, 0), (b_oa, 0), (b_ob, 0)], 0)
    assert st == 0, f"status={st}"
    res = b_res.tensor().numpy().view(np.uint64)
    print(f"\n=== EXP 1: Q4_K Dequant (pcycles/unit) ===")
    print(f"  mismatches={res[0]} (base0={res[1]:#018x}, lut0={res[2]:#018x})")
    print(f"  deq_base (i8)       : {res[3]} pcycles/unit")
    print(f"  deq_vlut16 (i8)     : {res[4]} pcycles/unit ({res[3]/max(res[4],1):.2f}x)")
    print(f"  deq_vlut16 (std)    : {res[5]} pcycles/unit ({res[3]/max(res[5],1):.2f}x)")

    max_e_r = struct.unpack("<f", struct.pack("<I", int(res[11])))[0]
    print(f"\n=== EXP 2: 35B Exact FP32 Router (T=256, H=2048, E=256) ===")
    print(f"  baseline (2x4)      : {res[6]} us")
    print(f"  opt (4x4+pad+stag)  : {res[7]} us ({res[6]/max(res[7],1):.2f}x) | max_err={max_e_r:.3e}")

    max_e_kq = struct.unpack("<f", struct.pack("<I", int(res[10])))[0]
    print(f"\n=== EXP 3: Pure W4A16 kq_matvec (8192x2048 = 9.44 MB) ===")
    print(f"  baseline (sf, inf=3): {res[8]} us ({9.44e6 / max(res[8],1) / 1e3:.1f} GB/s)")
    print(f"  opt (qf32, inf=5)   : {res[9]} us ({9.44e6 / max(res[9],1) / 1e3:.1f} GB/s) | max_err={max_e_kq:.3e}")
finally:
    sess.close()
