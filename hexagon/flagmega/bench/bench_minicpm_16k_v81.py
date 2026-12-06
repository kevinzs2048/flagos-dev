r"""Cold-Machine 16K Long-Context Compile & Benchmark Suite for MiniCPM5-15B-A2.5B and MiniCPM-V-4.7-35B-A3B on Hexagon v81.

Features:
  - Full 16K+ context (NUM_BLOCKS=65 => 16,640 tokens -> supports pp512..pp16384 AND tg32 @0/@4K/@8K/@16K)
  - MiniCPM5-15B-A2.5B (28L, 9.12 GB, 6 parts, PF512, 100% pinned)
  - MiniCPM-V-4.7-35B-A3B (40L, 21.16 GB, 14 parts, host_embedding=True frees 273 MiB Q4_K token_embd -> 16K + PF256 100% pinned!)
  - Cold-machine thermal guard: reads Windows WMI MSAcpi_ThermalZoneTemperature (QCOM0F5A / TZ36_0) and cools down before timed runs
  - Jitter control: multi-trial avg +/- std, min/max, DSP & Wall tok/s, plus self-consistency parity check (0 NaN/Inf)

Usage:
  # Compile (x64 venv):
  C:\Users\hj\.test-venv-3.11-x64\Scripts\python.exe -u bench_minicpm_16k_v81.py compile minicpm5
  C:\Users\hj\.test-venv-3.11-x64\Scripts\python.exe -u bench_minicpm_16k_v81.py compile minicpmv47 [--chunk 256]
  # Cold-machine Benchmark (ARM64 venv):
  C:\Users\hj\.test-venv-3.11\Scripts\python.exe -u bench_minicpm_16k_v81.py bench minicpm5
  C:\Users\hj\.test-venv-3.11\Scripts\python.exe -u bench_minicpm_16k_v81.py bench minicpmv47 [--chunk 256] [--overflow none]
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from bench_35b_40l_e2e import PART_SPLITS as MCV47_SPLITS, load_vocab, decode_tokens

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SDK = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
TOOLS = SDK / "tools" / "HEXAGON_Tools" / "21.0.04" / "Tools"

BLOCK_SIZE = 256
NUM_BLOCKS_16K = 65  # 65 * 256 = 16,640 tokens (fits full pp16384 + tg32 @16K!)

MC5_SPLITS = [
    ("p0", tuple(range(0, 5)), "prefix"),
    ("p1", tuple(range(5, 10)), "middle"),
    ("p2", tuple(range(10, 15)), "middle"),
    ("p3", tuple(range(15, 20)), "middle"),
    ("p4", tuple(range(20, 24)), "middle"),
    ("p5", tuple(range(24, 28)), "suffix"),
]

MODELS = {
    "minicpm5": {
        "name": "MiniCPM5-15B-A2.5B-Q4_K_M",
        "gguf": OUT / "models" / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "rdata_cache": OUT / "art_minicpm5_15b_28l" / "rdata_cache",
        "work": OUT / "art_minicpm5_15b_16k",
        "stage": OUT / "stage_minicpm5_15b_16k",
        "cat": "fmmc516k.cat",
        "splits": MC5_SPLITS,
        "default_chunk": 512,
        "host_embedding": False,
        "delayed_mmap": "1",
    },
    "minicpmv47": {
        "name": "MiniCPM-V-4.7-35B-A3B-Q4_K_M",
        "gguf": OUT / "models" / "MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf",
        "rdata_cache": OUT / "art_minicpmv47_35b" / "rdata_cache",
        "work": OUT / "art_minicpmv47_35b_16k",
        "stage": OUT / "stage_minicpmv47_35b_16k",
        "cat": "fmmcv4716k.cat",
        "splits": [(p, tuple(ls), role) for p, ls, role in MCV47_SPLITS],
        "default_chunk": 256,
        "host_embedding": True,
        "delayed_mmap": "1",
    },
}


def read_temps_c() -> dict[str, float]:
    """Read Qualcomm Windows ACPI thermal zones (QCOM0F5A die hotspot, TZ36_0 skin/soc)."""
    cmd = (
        "Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature "
        "-ErrorAction SilentlyContinue | Where-Object { $_.CurrentTemperature -gt 2732 } | "
        "ForEach-Object { \"$($_.InstanceName)=$([math]::Round(($_.CurrentTemperature-2732)/10.0,1))\" }"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True)
    out: dict[str, float] = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            k, v = line.strip().split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def hotspot_c(temps: dict[str, float]) -> tuple[float, float]:
    die = temps.get(r"ACPI\QCOM0F5A\64_0", max(temps.values()) if temps else -1.0)
    tz36 = temps.get(r"ACPI\ThermalZone\TZ36_0", -1.0)
    return die, tz36


def wait_cool(target_die_c: float = 52.0, max_wait_s: int = 90) -> tuple[float, float]:
    t0 = time.perf_counter()
    die, tz36 = hotspot_c(read_temps_c())
    if die <= 0 or die <= target_die_c:
        print(f"  [Thermal] Cold ready: die={die:.1f}C, TZ36={tz36:.1f}C", flush=True)
        return die, tz36
    print(f"  [Thermal] Cooling down from die={die:.1f}C (target <= {target_die_c:.1f}C, max {max_wait_s}s)...", flush=True)
    while time.perf_counter() - t0 < max_wait_s:
        time.sleep(5.0)
        die, tz36 = hotspot_c(read_temps_c())
        if die <= target_die_c:
            break
    print(f"  [Thermal] Ready after {time.perf_counter()-t0:.0f}s: die={die:.1f}C, TZ36={tz36:.1f}C", flush=True)
    return die, tz36


def _arg_val(flag: str, default: str | None = None) -> str | None:
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def _parse_overflow() -> tuple[int, ...]:
    val = _arg_val("--overflow", "none")
    if not val or val.lower() in ("none", "off", ""):
        return ()
    return tuple(int(x) for x in val.split(",") if x.strip())


def do_compile(key: str, chunk: int, force: bool = False) -> None:
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    def _stub(source, output, **kwargs):
        p = Path(output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x7fELF")
        return p
    cpp_pkg.build_cpp_package = _stub

    os.environ["HEXAGON_SDK_ROOT"] = str(SDK)
    os.environ["HEXAGON_TOOLS_ROOT"] = str(TOOLS)
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    cfg = MODELS[key]
    work: Path = cfg["work"]
    work.mkdir(parents=True, exist_ok=True)
    rdata_cache: Path = cfg["rdata_cache"]
    rdata_cache.mkdir(parents=True, exist_ok=True)
    host_emb = bool(cfg["host_embedding"])

    ckpt = GGUFCheckpoint(cfg["gguf"])
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")
    t_all = time.perf_counter()
    print(f"=== Compiling {cfg['name']} (16K+ ctx nb={NUM_BLOCKS_16K}, Dec + PF{chunk}, host_emb={host_emb}) ===", flush=True)

    sources: list[Path] = []
    for phase_tag, phase, nt in [("dec", "decode", 1), (f"pf{chunk}", "prefill", chunk)]:
        for pname, layers, role in cfg["splits"]:
            out_dir = work / f"{phase_tag}_{pname}"
            src_path = out_dir / "generated_kernels.cpp"
            if force or not src_path.is_file() or not (out_dir / "artifact.json").is_file():
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                t0 = time.perf_counter()
                imp = Qwen35DenseImporter(
                    ckpt,
                    layers=layers,
                    part=role,
                    execution_phase=phase,
                    num_tokens=nt,
                    block_size=BLOCK_SIZE,
                    num_blocks=NUM_BLOCKS_16K,
                    numerics="hexagon-v73-decode" if phase == "decode" else "hexagon-v73-prefill-fp16-softmax",
                    last_logits=(phase == "prefill" and role in (None, "suffix")),
                    host_embedding=(host_emb and role in (None, "prefix")),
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
                print(f"  Rendered {phase_tag}_{pname} (L{layers[0]}..{layers[-1]}) in {time.perf_counter()-t0:.1f}s", flush=True)
            else:
                print(f"  Reusing  {phase_tag}_{pname}", flush=True)
            sources.append(src_path)

    # Verify 100% bit-identical rdata between decode & prefill on every part
    tot_rdata = 0
    for pname, _, _ in cfg["splits"]:
        md = json.loads((work / f"dec_{pname}" / "artifact.json").read_text())["rdata"]
        mp = json.loads((work / f"pf{chunk}_{pname}" / "artifact.json").read_text())["rdata"]
        tot_rdata += int(md["nbytes"])
        if md["sha256"] != mp["sha256"] or md["nbytes"] != mp["nbytes"]:
            raise RuntimeError(f"rdata mismatch on {pname}: dec={md['nbytes']} vs pf={mp['nbytes']}")
    print(f"  Verified 100% bit-identical rdata across {len(cfg['splits'])} parts (total {tot_rdata/1073741824:.3f} GiB)", flush=True)

    so_path = work / f"lib{key}_pf{chunk}_16k.so"
    tl = time.perf_counter()
    if len(sources) >= 20:
        from flagmega.codegen.cpp.build import hexagon_v73_toolchain, _link_hexagon_programs
        obj_dir = so_path.parent / (so_path.name + ".objects")
        obj_dir.mkdir(parents=True, exist_ok=True)
        _link_hexagon_programs(hexagon_v73_toolchain(), [p.resolve() for p in sources], so_path.resolve(),
                               obj_dir, ("-mlong-calls",), ("-Wl,-Bsymbolic",))
    else:
        build_hexagon_program_library(sources, so_path)
    print(
        f"Linked {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} progs) "
        f"in {time.perf_counter()-tl:.1f}s | total {time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def do_bench(key: str, chunk: int) -> None:
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = MODELS[key]
    work: Path = cfg["work"]
    stage: Path = cfg["stage"]
    so_path = work / f"lib{key}_pf{chunk}_16k.so"
    overflow = _parse_overflow()

    package_and_sign(stage, [SKEL, so_path], cat_name=cfg["cat"])
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(SDK_MCDM)
    os.environ["ADSP_LIBRARY_PATH"] = f"{stage};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    n_parts = len(cfg["splits"])
    dec_dirs = [work / f"dec_{pname}" for pname, _, _ in cfg["splits"]]
    pf_dirs = [work / f"pf{chunk}_{pname}" for pname, _, _ in cfg["splits"]]

    # Cool down before loading & benchmarking!
    wait_cool(target_die_c=50.0, max_wait_s=90)

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(str(stage / so_path.name), list(range(n_parts)))],
        overflow_parts=overflow,
    )
    try:
        info = backend.info()
        tot_rdata = sum(p["rdata_bytes"] for p in info["parts"]) / 1073741824
        print(
            f"\n=== COLD 16K BENCH: {cfg['name']} (rdata={tot_rdata:.3f} GiB, PF{chunk}, cap={info['capacity']}, "
            f"overflow={overflow}) | load={info['load_ms']/1000:.1f}s | prepare={backend.prepare_ms/1000:.1f}s ===",
            flush=True,
        )

        # Warmup 1 short decode + 1 short prefill chunk, then cool!
        backend.reset()
        backend.append(785)
        backend.reset()
        backend._prefill_chunk([785] * chunk, head=True)
        wait_cool(target_die_c=50.0, max_wait_s=60)

        # 1. Decode tg32 @0 (3 trials)
        d_tps_list, w_tps_list = [], []
        for tr in range(3):
            backend.reset()
            tok = 785
            dsp_us = []
            t0 = time.perf_counter()
            for _ in range(32):
                backend.append(tok)
                dsp_us.append(sum(p.dsp_us for p in backend.parts))
                tok = int(backend.token.item())
            w_ms = (time.perf_counter() - t0) * 1000.0 / 32.0
            d_ms = float(np.mean(dsp_us)) / 1000.0
            d_tps_list.append(1000.0 / d_ms)
            w_tps_list.append(1000.0 / w_ms)
        die, tz36 = hotspot_c(read_temps_c())
        print(
            f"  [Decode tg32 @    0] DSP={np.mean(d_tps_list):6.2f} +/- {np.std(d_tps_list):4.2f} tok/s "
            f"(best {np.max(d_tps_list):.2f}) | Wall={np.mean(w_tps_list):6.2f} +/- {np.std(w_tps_list):4.2f} tok/s "
            f"| fin={bool(torch.isfinite(backend.logits).all())} | die={die:.1f}C",
            flush=True,
        )

        # 2. Native Prefill pp512, 1024, 2048, 4096, 8192, 16384 (cold-gated!)
        base_toks = [100 + (i * 97) % 10000 for i in range(chunk)]
        for pp in (512, 1024, 2048, 4096, 8192, 16384):
            if pp >= 4096:
                wait_cool(target_die_c=52.0, max_wait_s=60)
            n_chunks = pp // chunk
            trials = 3 if pp <= 2048 else (2 if pp <= 8192 else 2)
            d_tps_runs, w_tps_runs, d_ms_runs = [], [], []
            for _ in range(trials):
                backend.reset()
                td_us = 0.0
                tw0 = time.perf_counter()
                for c in range(n_chunks):
                    toks = [(t + c * 31) % 100000 for t in base_toks]
                    backend._prefill_chunk(toks, head=(c == n_chunks - 1))
                    td_us += sum(p.dsp_us for p in backend.prefill_sets[chunk])
                w_ms = (time.perf_counter() - tw0) * 1000.0
                d_ms = td_us / 1000.0
                d_ms_runs.append(d_ms)
                d_tps_runs.append(pp / (d_ms / 1000.0))
                w_tps_runs.append(pp / (w_ms / 1000.0))
            lg = backend.logits.detach().cpu().float().numpy().reshape(-1)
            die, tz36 = hotspot_c(read_temps_c())
            print(
                f"  [Native pp{pp:5d}] DSP={np.mean(d_tps_runs):7.2f} +/- {np.std(d_tps_runs):5.2f} tok/s "
                f"(best {np.max(d_tps_runs):7.2f}, TTFT {np.mean(d_ms_runs)/1000:5.2f}s) | "
                f"Wall={np.mean(w_tps_runs):7.2f} +/- {np.std(w_tps_runs):5.2f} tok/s | "
                f"fin={bool(np.isfinite(lg).all())} top1={int(np.argmax(lg))} | die={die:.1f}C",
                flush=True,
            )

            # Immediately run tg32 @4096, @8192, @16384 on the populated KV cache!
            if pp in (4096, 8192, 16384):
                tok = int(np.argmax(lg))
                dsp_us = []
                tw0 = time.perf_counter()
                for _ in range(32):
                    backend.append(tok)
                    dsp_us.append(sum(p.dsp_us for p in backend.parts))
                    tok = int(backend.token.item())
                w_ms = (time.perf_counter() - tw0) * 1000.0 / 32.0
                d_ms = float(np.mean(dsp_us)) / 1000.0
                die, _ = hotspot_c(read_temps_c())
                print(
                    f"  [Decode tg32 @{pp:5d}] DSP={1000/d_ms:6.2f} tok/s ({d_ms:5.2f}ms) | "
                    f"Wall={1000/w_ms:6.2f} tok/s ({w_ms:5.2f}ms) | fin={bool(torch.isfinite(backend.logits).all())} | die={die:.1f}C",
                    flush=True,
                )

        # 3. Self-Consistency Accuracy Check: pf(chunk) vs decode(chunk)
        chk_toks = [100 + (i * 37) % 5000 for i in range(chunk)]
        backend.reset()
        backend.prefill(chk_toks)
        pf_lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
        backend.reset()
        for t in chk_toks:
            backend.append(t)
        dec_lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
        cos = float(np.dot(pf_lg, dec_lg) / (np.linalg.norm(pf_lg) * np.linalg.norm(dec_lg) + 1e-12))
        print(
            f"  [Self-Check pf{chunk} vs dec{chunk}] cos={cos:.6f} | "
            f"top1={'MATCH' if int(np.argmax(pf_lg))==int(np.argmax(dec_lg)) else 'DIFF'} ({int(np.argmax(pf_lg))} vs {int(np.argmax(dec_lg))})",
            flush=True,
        )
    finally:
        backend.close()


if __name__ == "__main__":
    act = sys.argv[1]
    key = sys.argv[2]
    chunk = int(_arg_val("--chunk", str(MODELS[key]["default_chunk"])))
    if act == "compile":
        do_compile(key, chunk, force=("--force" in sys.argv))
    elif act == "bench":
        do_bench(key, chunk)
    else:
        raise SystemExit(f"Unknown action {act!r}")
