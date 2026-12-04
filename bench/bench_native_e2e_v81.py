"""100% Pure FlagMega Native End-to-End Prefill (pp256 / pp512 / pp1024) + Decode on Hexagon v81
for Qwen3-1.7B-Q4_K_M and Qwen3.5-4B-Q4_K_M (reusing rdata_cache, ZERO llama.cpp!).
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from bench_mtp_verify_v81 import SPECS, OUT, SKEL


def build_native(key: str):
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    def _stub_build_cpp_package(source, output, **kwargs):
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x7fELF")
        return out_p
    cpp_pkg.build_cpp_package = _stub_build_cpp_package

    cfg = SPECS[key]
    work: Path = cfg["work"]
    work.mkdir(parents=True, exist_ok=True)
    rdata_cache = work / "rdata_cache"
    rdata_cache.mkdir(parents=True, exist_ok=True)
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    ckpt = GGUFCheckpoint(cfg["gguf"])
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")

    programs = [
        ("dec", "decode", 1, False, "hexagon-v73-decode"),
        ("pf256", "prefill", 256, True, "hexagon-v73-prefill-fp16-softmax"),
    ]
    t_all = time.perf_counter()
    sources = []
    for prog_name, phase, ntok, last_logits, numerics in programs:
        for pname, part_role, layers in cfg["splits"]:
            out_dir = work / f"{prog_name}_{pname}"
            src_path = out_dir / "generated_kernels.cpp"
            if not src_path.is_file() or not (out_dir / "artifact.json").is_file():
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                tp = time.perf_counter()
                imp = Qwen35DenseImporter(
                    ckpt,
                    layers=layers,
                    part=part_role,
                    execution_phase=phase,
                    num_tokens=ntok,
                    last_logits=last_logits and (part_role in (None, "suffix")),
                    block_size=cfg["block_size"],
                    num_blocks=cfg["num_blocks"],
                    numerics=numerics,
                )
                mod = imp.import_module()
                compiled = Compiler(opts).compile(mod).module
                write_artifact(
                    compiled,
                    out_dir,
                    target="hexagon-v73",
                    checkpoint=ckpt,
                    emit_executable=True,
                    codegen_backend="cpp",
                    rdata_cache_dir=rdata_cache,
                )
                del imp, mod, compiled
                gc.collect()
                print(f"  rendered {prog_name}_{pname} (M={ntok}, {numerics}) in {time.perf_counter()-tp:.1f}s", flush=True)
            else:
                print(f"  reusing  {prog_name}_{pname}", flush=True)
            sources.append(src_path)

    so_path = work / f"lib{key.replace('.', 'p')}_native_pf256.so"
    tl = time.perf_counter()
    build_hexagon_program_library(sources, so_path)
    print(
        f"Linked {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} programs) "
        f"in {time.perf_counter()-tl:.1f}s | total {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def bench_native(key: str):
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = SPECS[key]
    work: Path = cfg["work"]
    so_path = work / f"lib{key.replace('.', 'p')}_native_pf256.so"
    stg = OUT / f"stage_{key.replace('.', 'p')}_native_pf256"
    package_and_sign(stg, [SKEL, so_path], cat_name=f"fmnat{key.replace('.', '')}.cat")

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    n_parts = len(cfg["splits"])
    dec_dirs = [work / f"dec_{p}" for p, _, _ in cfg["splits"]]
    pf_dirs = [work / f"pf256_{p}" for p, _, _ in cfg["splits"]]

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(str(stg / so_path.name), list(range(n_parts)))],
    )
    try:
        info = backend.info()
        print(
            f"\n=== 100% PURE FLAGMEGA NATIVE PREFILL + DECODE ({cfg['name']}) | "
            f"load={info['load_ms']/1000:.2f}s | prepare={backend.prepare_ms/1000:.2f}s ===",
            flush=True,
        )
        # Warmup
        prompt_256 = [785, 29382, 34475, 429, 264, 11136, 429, 1084] * 32
        backend.reset()
        backend.prefill(prompt_256)

        # Accuracy check: last token of pp256 vs step-by-step M=1 on first 32 tokens? Or just finite + top1 check
        lg_pf = backend.logits.detach().cpu().float().numpy().reshape(-1)
        print(
            f"  [Sanity pp256] finite={bool(np.isfinite(lg_pf).all())} | top1={int(np.argmax(lg_pf))} | max_logit={float(np.max(lg_pf)):.2f}",
            flush=True,
        )

        # Benchmark pp256, pp512, pp1024 (TTFT = zero handoff!)
        for plen in (256, 512, 1024):
            toks = (prompt_256 * ((plen + 255) // 256))[:plen]
            times_ms = []
            for _ in range(3):
                backend.reset()
                t0 = time.perf_counter()
                backend.prefill(toks)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            avg_ms = float(np.mean(times_ms))
            min_ms = float(np.min(times_ms))
            print(
                f"  [Native pp{plen:4d}] TTFT avg={avg_ms:6.1f} ms ({plen*1000/avg_ms:7.1f} tok/s) | "
                f"min={min_ms:6.1f} ms ({plen*1000/min_ms:7.1f} tok/s) | ZERO handoff!",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    action = sys.argv[1]
    key = sys.argv[2]
    if action == "build":
        build_native(key)
    elif action == "bench":
        bench_native(key)
    else:
        raise SystemExit(f"Unknown action {action!r}")
