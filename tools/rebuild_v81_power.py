"""Patch existing 4B-scale prefill & decode artifacts with v81 HMX_v2 + DDR perf mode
power voting, rebuild in parallel, and benchmark both Prefill (4K-32K) and Decode!
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flagmega.codegen.cpp.build as b

OLD_VOTE = '#include "HAP_power.h"'
NEW_VOTE = (
    '#include "HAP_power.h"\n'
    '#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)\n'
    '#include "HAP_dcvs.h"\n'
    '#endif'
)

OLD_SLEEP = (
    '    request.dcvs_v3.sleep_disable = TRUE;\n'
    '    if (HAP_power_set(&client, &request)) return 94;'
)
NEW_SLEEP = (
    '    request.dcvs_v3.sleep_disable = TRUE;\n'
    '#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)\n'
    '    HAP_set_dcvs_v3_protected_bus_corners(&request, 1);\n'
    '    HAP_set_ddr_perf_mode(&request, 1);\n'
    '#endif\n'
    '    if (HAP_power_set(&client, &request)) return 94;\n'
    '    __builtin_memset(&request, 0, sizeof(request));\n'
    '    request.type = HAP_power_set_HVX;\n'
    '    request.hvx.power_up = TRUE;\n'
    '    HAP_power_set(&client, &request);'
)


def patch_and_build(art_name: str):
    tc = b.hexagon_v73_toolchain()
    art = Path(r"C:\Users\hj\fm-v81") / art_name
    src = art / "generated_kernels.cpp"
    txt = src.read_text(encoding="utf-8")
    if "HAP_set_ddr_perf_mode" not in txt:
        txt = txt.replace(OLD_VOTE, NEW_VOTE, 1).replace(OLD_SLEEP, NEW_SLEEP, 1)
        src.write_bytes(txt.encode("utf-8"))
    so = art / "libflagmega_generated.so"
    t0 = time.perf_counter()
    subprocess.run(tc.command(src, so), check=True)
    mpath = art / "artifact.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    sbytes = src.read_bytes()
    lbytes = so.read_bytes()
    sh = hashlib.sha256(sbytes).hexdigest()
    lh = hashlib.sha256(lbytes).hexdigest()
    for sec in m["sections"]:
        if sec.get("name") == "codegen.source":
            sec["nbytes"] = len(sbytes)
            sec["sha256"] = sh
        elif sec.get("name") == "codegen.library":
            sec["nbytes"] = len(lbytes)
            sec["sha256"] = lh
    if "source_sha256" in m.get("codegen", {}):
        m["codegen"]["source_sha256"] = sh
    if "library_sha256" in m.get("codegen", {}):
        m["codegen"]["library_sha256"] = lh
    if "library_nbytes" in m.get("codegen", {}):
        m["codegen"]["library_nbytes"] = len(lbytes)
    mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Rebuilt {art_name} in {time.perf_counter() - t0:.1f}s ({len(lbytes)} bytes)", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] or [
        "art_4b4l_q8_0_prefill256_32k_v81",
        "art_4b4l_q4_k_prefill256_32k_v81",
        "art_4b4l_q8_0_v81",
        "art_4b4l_q4_k_v81",
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(patch_and_build, targets))
