import os, subprocess, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from flagmega.runtime.device.hexagon import HexagonSession

OUT = Path(r"C:\Users\hj\fm-v81")
SRC = OUT / "bench_r13.cpp"
SO = OUT / "libbench_r13.so"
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
    f"-I{INC}", str(SRC), "-o", str(SO),
    "-nostdlib", str(TOOLS / r"target\hexagon\lib\v81\G0\pic\libgcc.a"), "-Wl,-Bsymbolic",
]
t0 = time.perf_counter()
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stderr)
    sys.exit(1)
print(f"Compiled {SO.name} in {time.perf_counter()-t0:.1f}s", flush=True)

stg = OUT / "stage_r13"
package_and_sign(stg, [SKEL, SO], cat_name="fmr13.cat")
os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")

sess = HexagonSession(str(stg / SO.name), session=0)
try:
    rng = np.random.default_rng(11)
    b_res = sess.allocate(32 * 8)
    b_a = sess.allocate(256 * 2048 * 4)
    b_b = sess.allocate(256 * 2048 * 4)
    b_mid = sess.allocate(256 * 2048 * 4)
    b_out = sess.allocate(256 * 2048 * 4)
    b_rtr = sess.allocate(256 * 2048 * 4)
    b_st = sess.allocate(32 * 128 * 128 * 4)
    b_qkv = sess.allocate(131072)
    for b in [b_a, b_b, b_rtr, b_st, b_qkv]:
        b.tensor().numpy().view(np.float32)[:] = rng.standard_normal(b.nbytes // 4).astype(np.float32) * 0.2
    try:
        rc, du, hu = sess.launch([(b, 0) for b in [b_res, b_a, b_b, b_mid, b_out, b_rtr, b_st, b_qkv]], 0)
    except Exception as e:
        print("LAUNCH ERR:", e, "res=", b_res.tensor().numpy().view(np.uint64)[:16])
        raise
    assert rc == 0, f"rc={rc}"
    s = b_res.tensor().numpy().view(np.uint64)
    print(f"\n=== EXP 1: 2MB Chain (add -> norm_handoff -> router_read) ===")
    print(f"  NT stores    : add={s[0]:4d}us | norm={s[1]:4d}us | read={s[2]:4d}us | SUM={s[0]+s[1]+s[2]:4d}us")
    print(f"  Plain stores : add={s[3]:4d}us | norm={s[4]:4d}us | read={s[5]:4d}us | SUM={s[3]+s[4]+s[5]:4d}us")
    import struct
    we = struct.unpack("<f", struct.pack("<I", int(s[13])))[0]
    print(f"\n=== EXP 2: 35B Router (T=256, H=2048, E=256) ===")
    print(f"  router cold={s[6]}us | router warm={s[7]}us | moe_select_scalar={s[8]}us | moe_select_hvx={s[11]}us | id_mis={s[12]} max_w_err={we:.3e}")
    print(f"\n=== EXP 3: GDN Decode (32h x 128x128 = 2MB state, cold DDR) ===")
    print(f"  baseline (2D 32r, nbuf=4) : {s[9]} us")
    print(f"  opt (1D 64r, nbuf=6, FMA) : {s[10]} us")
finally:
    sess.close()
