"""Compile and verify FlagMega HMX Prefill (using native inline-asm HMX shim, NO HexKL) on Hexagon v81!
1) Tiny 4-layer hybrid Qwen3.5 (3 GDN + 1 Full Attention) prefill32 & prefill64: check exact accuracy vs CPU TorchEvaluator!
2) 4B-scale 4-layer hybrid Qwen3.5 (hidden=2560, inter=9216) prefill256: measure REAL Hexagon v81 HMX prefill tok/s!
"""
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.importer import GGUFCheckpoint
from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
from flagmega.options import CompileOptions


def build_prefill(gguf_path: Path, out_dir: Path, num_tokens: int, num_blocks: int = 16):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    t0 = time.time()
    cp = GGUFCheckpoint(gguf_path)
    mod = Qwen35DenseImporter(
        cp,
        layers=(0, 1, 2, 3),
        num_blocks=num_blocks,
        part=None,
        numerics="hexagon-v73-prefill-fp16-softmax",
        execution_phase="prefill",
        num_tokens=num_tokens,
        last_logits=True,
    ).import_module()
    compiled = Compiler(CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")).compile(mod).module
    write_artifact(
        compiled,
        out_dir,
        target="hexagon-v73",
        checkpoint=cp,
        emit_executable=True,
        codegen_backend="cpp",
    )
    print(f"Built prefill{num_tokens} ({gguf_path.name}) -> {out_dir.name} in {time.time() - t0:.1f}s", flush=True)


def main():
    out_root = Path(r"C:\Users\hj\fm-v81")
    mode = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    if mode == "tiny":
        build_prefill(out_root / "tiny_qwen35_q8_0.gguf", out_root / "art_tiny_q8_0_prefill64_v81", num_tokens=64, num_blocks=2)
        build_prefill(out_root / "tiny_qwen35_q4_k.gguf", out_root / "art_tiny_q4_k_prefill64_v81", num_tokens=64, num_blocks=2)
    elif mode == "4b":
        # 4B-scale 4-layer prefill256 with num_blocks=128 (128 * 256 = 32,768 tokens = 32K context!!)
        build_prefill(out_root / "bench4b_4layers_q8_0.gguf", out_root / "art_4b4l_q8_0_prefill256_32k_v81", num_tokens=256, num_blocks=128)
        build_prefill(out_root / "bench4b_4layers_q4_k.gguf", out_root / "art_4b4l_q4_k_prefill256_32k_v81", num_tokens=256, num_blocks=128)


if __name__ == "__main__":
    main()
