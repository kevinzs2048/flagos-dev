r"""Multi-Model Long-Context (4K / 8K) Compile, Benchmark & Self-Consistency Suite on Hexagon v81.

Supports:
  - 1.7b          : Qwen3-1.7B-Q4_K_M (28L Dense Full-Attn, QK-Norm, 16Q/8KV, H=2048)
  - 4b            : Qwen3.5-4B-Q4_K_M (32L Hybrid 24 GDN + 8 Full-Attn, 16Q/4KV, D=256, H=2560)
  - minicpm5_15b  : MiniCPM5-15B-A2.5B-Q4_K_M (28L Full-Attn + 27 MoE 160E Top-16, No QK-Norm, 32Q/2KV, H=2048)

All models configured for 8K context (block_size=256, num_blocks=32 => 8192 tokens) + PF_CHUNK (default 512).

Usage:
  # Compile (x64 venv with ortools):
  C:\Users\hj\.test-venv-3.11-x64\Scripts\python.exe bench_longctx_v81.py compile 1.7b [--chunk 512] [--force]
  # Benchmark on Hexagon v81 (ARM64 venv):
  C:\Users\hj\.test-venv-3.11\Scripts\python.exe bench_longctx_v81.py bench 1.7b [--chunk 512]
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

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SDK = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
TOOLS = SDK / "tools" / "HEXAGON_Tools" / "21.0.04" / "Tools"

BLOCK_SIZE = 256
NUM_BLOCKS = 32  # 8192 context (+ 1 extra? wait: 8192 exact -> 32 blocks for pp8192, let's use 33 so tg32@8k also fits!)
NUM_BLOCKS_8K_PLUS = 33  # 8448 max context -> supports full pp8192 + tg32 @ 8K!

MODELS = {
    "1.7b": {
        "name": "Qwen3-1.7B-Q4_K_M",
        "gguf": OUT / "models" / "Qwen3-1.7B-Q4_K_M.gguf",
        "rdata_cache": OUT / "art_qwen3_1p7b_mtp" / "rdata_cache",
        "work": OUT / "art_longctx_1p7b_8k",
        "stage": OUT / "stage_longctx_1p7b_8k",
        "cat": "fmlc17b.cat",
        "splits": [("p0", None, list(range(28)))],
        "delayed_mmap": "0",
    },
    "4b": {
        "name": "Qwen3.5-4B-Q4_K_M",
        "gguf": OUT / "models" / "Qwen3.5-4B-Q4_K_M.gguf",
        "rdata_cache": OUT / "art_qwen35_4b_mtp" / "rdata_cache",
        "work": OUT / "art_longctx_4b_8k",
        "stage": OUT / "stage_longctx_4b_8k",
        "cat": "fmlc4b.cat",
        "splits": [
            ("p0", "prefix", list(range(0, 16))),
            ("p1", "suffix", list(range(16, 32))),
        ],
        "delayed_mmap": "0",
    },
    "minicpm5_15b": {
        "name": "MiniCPM5-15B-A2.5B-Q4_K_M",
        "gguf": OUT / "models" / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "rdata_cache": OUT / "art_minicpm5_15b_28l" / "rdata_cache",
        "work": OUT / "art_longctx_mc5_15b_8k",
        "stage": OUT / "stage_longctx_mc5_15b_8k",
        "cat": "fmlcmc5.cat",
        "splits": [
            ("p0", "prefix", list(range(0, 5))),
            ("p1", "middle", list(range(5, 10))),
            ("p2", "middle", list(range(10, 15))),
            ("p3", "middle", list(range(15, 20))),
            ("p4", "middle", list(range(20, 24))),
            ("p5", "suffix", list(range(24, 28))),
        ],
        "delayed_mmap": "1",
    },
}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def do_compile(key: str, chunk: int = 512, force: bool = False) -> None:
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

    ckpt = GGUFCheckpoint(cfg["gguf"])
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")

    t_all = time.perf_counter()
    print(f"=== Compiling {cfg['name']} (8K+ ctx, {NUM_BLOCKS_8K_PLUS}x{BLOCK_SIZE}, Dec + PF{chunk}) ===", flush=True)
    sources: list[Path] = []
    for phase_tag, phase, nt in [("dec", "decode", 1), (f"pf{chunk}", "prefill", chunk)]:
        for pname, role, layers in cfg["splits"]:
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
                    num_blocks=NUM_BLOCKS_8K_PLUS,
                    numerics="hexagon-v73-decode" if phase == "decode" else "hexagon-v73-prefill-fp16-softmax",
                    last_logits=(phase == "prefill" and role in (None, "suffix")),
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
                print(f"  compiled {phase_tag}_{pname} (L{layers[0]}..{layers[-1]}) in {time.perf_counter()-t0:.1f}s", flush=True)
            else:
                print(f"  reusing  {phase_tag}_{pname}", flush=True)
            sources.append(src_path)

    so_path = work / f"lib{key.replace('.', 'p')}_pf{chunk}_8k.so"
    tl = time.perf_counter()
    build_hexagon_program_library(sources, so_path)
    print(
        f"  linked {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB, {len(sources)} progs) "
        f"in {time.perf_counter()-tl:.1f}s | TOTAL={time.perf_counter()-t_all:.1f}s",
        flush=True,
    )


def do_bench(key: str, chunk: int = 512) -> None:
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = MODELS[key]
    work: Path = cfg["work"]
    stage: Path = cfg["stage"]
    so_name = f"lib{key.replace('.', 'p')}_pf{chunk}_8k.so"
    so_path = work / so_name
    package_and_sign(stage, [SKEL, so_path], cat_name=cfg["cat"])

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stage};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    dec_dirs = [work / f"dec_{p}" for p, _, _ in cfg["splits"]]
    pf_dirs = [work / f"pf{chunk}_{p}" for p, _, _ in cfg["splits"]]

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=pf_dirs,
        session_groups=[(str(stage / so_name), list(range(len(cfg["splits"]))))],
    )
    try:
        info = backend.info()
        print(
            f"\n================ {cfg['name']} LONG-CTX (8K, PF{chunk}) Hexagon v81 BENCH ================\n"
            f"  load={info['load_ms']/1000:.2f}s | prepare={backend.prepare_ms/1000:.2f}s | parts={len(cfg['splits'])}",
            flush=True,
        )
        # Warmup decode + 1 prefill chunk
        backend.reset()
        tok = 785
        for _ in range(4):
            backend.append(tok)
            tok = int(backend.token.item())
        backend.reset()
        backend.prefill([(i * 31 + 17) % 10000 for i in range(chunk)])

        # 1. Decode tg32 @ kv=0
        backend.reset()
        tok = 785
        d_us, h_us = [], []
        for _ in range(32):
            backend.append(tok)
            d_us.append(sum(p.dsp_us for p in backend.parts))
            h_us.append(sum(p.host_us for p in backend.parts))
            tok = int(backend.token.item())
        d_ms, h_ms = float(np.mean(d_us)) / 1000.0, float(np.mean(h_us)) / 1000.0
        print(
            f"  [tg32 @ kv=0]    DSP={d_ms:.2f} ms ({1000/d_ms:.2f} tok/s) | Host={h_ms:.2f} ms ({1000/h_ms:.2f} tok/s) | "
            f"fin={bool(torch.isfinite(backend.logits).all().item())}",
            flush=True,
        )

        # 2. Prefill pp512 / pp1024 / pp4096 / pp8192 (+ tg32 @ kv=4096 and kv=8192!)
        for plen in (512, 1024, 4096, 8192):
            if plen % chunk != 0:
                continue
            prompt = [(i * 37 + 11) % 30000 for i in range(plen)]
            backend.reset()
            t0 = time.perf_counter()
            backend.prefill(prompt)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            fin = bool(torch.isfinite(backend.logits).all().item())
            top1 = int(backend.token.item())
            print(
                f"  [pp{plen:4d}]        wall={wall_ms:7.2f} ms ({plen*1000.0/wall_ms:7.1f} tok/s) | "
                f"top1={top1:6d} | fin={fin}",
                flush=True,
            )
            if plen in (4096, 8192):
                tok = top1
                d_us, h_us = [], []
                for _ in range(32):
                    backend.append(tok)
                    d_us.append(sum(p.dsp_us for p in backend.parts))
                    h_us.append(sum(p.host_us for p in backend.parts))
                    tok = int(backend.token.item())
                d_ms, h_ms = float(np.mean(d_us)) / 1000.0, float(np.mean(h_us)) / 1000.0
                print(
                    f"  [tg32 @ kv={plen}] DSP={d_ms:.2f} ms ({1000/d_ms:.2f} tok/s) | Host={h_ms:.2f} ms ({1000/h_ms:.2f} tok/s) | "
                    f"fin={bool(torch.isfinite(backend.logits).all().item())}",
                    flush=True,
                )

        # 3. Self-Consistency: pf(chunk) vs step-by-step dec(chunk)
        prompt_sc = [(i * 29 + 5) % 20000 for i in range(chunk)]
        backend.reset()
        backend.prefill(prompt_sc)
        pf_lg = backend.logits.float().cpu().numpy().copy()

        backend.reset()
        for t in prompt_sc:
            backend.append(t)
        dec_lg = backend.logits.float().cpu().numpy().copy()
        c = _cos(pf_lg, dec_lg)
        t_pf, t_dec = int(np.argmax(pf_lg)), int(np.argmax(dec_lg))
        print(
            f"  [Self-Consistency pf{chunk} vs dec{chunk}] cos={c:.6f} | top1={t_pf} vs {t_dec} "
            f"({'MATCH' if t_pf == t_dec else 'DIFF'})",
            flush=True,
        )
    finally:
        backend.close()


if __name__ == "__main__":
    cmd = sys.argv[1]
    key = sys.argv[2]
    chunk = 512
    if "--chunk" in sys.argv:
        chunk = int(sys.argv[sys.argv.index("--chunk") + 1])
    if cmd == "compile":
        do_compile(key, chunk=chunk, force=("--force" in sys.argv))
    elif cmd == "bench":
        do_bench(key, chunk=chunk)
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
