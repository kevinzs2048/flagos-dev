# FlagMega Hexagon v81 — Verification, Benchmark & Dev Tooling

Development scripts, hardware verification suites, end-to-end benchmarks, microbenchmarks, profiling tools, and Windows ARM64 FastRPC host/DSP adapters for **FlagMega on Qualcomm Hexagon v81** (Snapdragon X2 Elite / `X2E88100`, 8×128B HVX + 1×HMX + 8 MB VTCM).

Companion compiler/runtime repository: [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) (branch `hexagon-v81`, based on [`flagos-ai/FlagMega`](https://github.com/flagos-ai/FlagMega)).

---

## Directory Layout

```text
hexagon/
├── verify/       # 18/18 All-Op Golden Suite (vs PyTorch FP32) & cross-engine llama.cpp CPU verification
├── bench/        # End-to-end Decode/Prefill/Speculative/MTP benchmarks (Qwen3-1.7B, Qwen3.5-4B, Qwen3.6-35B, MiniCPM-V-4.7-35B)
├── microbench/   # Standalone C++/C HVX/HMX/UDMA kernel & DDR bandwidth microbenchmarks
├── tools/        # Artifact builders, Windows MCDM signing/packaging, profiling & GGUF utilities
├── win_host/     # Windows ARM64 FastRPC MCDM host shim & DSP runner IDL/wrapper sources
├── reports/      # Executive HTML slide deck & detailed Hexagon v81 verification report
└── commonir/     # FlagTree CommonIR (FLIR tile.*) -> Hexagon C++17 pure-generative backend, patches, lit tests & QCS8550 benchmarks
```

---

## Quick Start

### 1. Prerequisites
- Standalone `FlagMega` (`hexagon-v81` branch) installed into your Python environment (`import flagmega`).
- Qualcomm Hexagon SDK (`HEXAGON_SDK_ROOT`) and Hexagon Tools (`HEXAGON_TOOLS_ROOT`, e.g. `21.0.04`).
- Optional `gguf` (`llama.cpp/gguf-py`) and `ortools==9.10.4067` for compiling models from GGUF checkpoints.
- Precision policy: keep `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` (strict zero-precision-loss mode).

### 2. Core Verification Suites
- **All-Operator Golden Suite (18/18 vs PyTorch FP32)** (`verify/verify_all_ops_v81.py`):
  ```powershell
  # Build DSP test library against FlagMega FTT Hexagon headers
  python verify/verify_all_ops_v81.py build
  # Execute all 18 operator families on real Hexagon v81 hardware
  python verify/verify_all_ops_v81.py run
  ```
- **Cross-Engine Verification vs Independent `llama.cpp` Pure CPU** (`verify/verify_cross_engine_v81.py`):
  Compares full-model Decode (140 tokens crossing `kv_len=128`), Perplexity (ΔPPL), KL divergence, Top-1/Top-5 agreement, and native HMX Prefill (`pf256`) directly against independent `llama.cpp` pure CPU (`dev_name="CPU"`).

### 3. End-to-End Real Model Benchmarks
- **MiniCPM-V-4.7-35B-A3B (`Q4_K_M`, 40L, 21.16 GB, 256E MoE + 30 GDN + 10 FullAttn)**:
  ```powershell
  python bench/bench_minicpmv47_35b_v81.py compile
  python bench/bench_minicpmv47_35b_v81.py bench
  python bench/bench_minicpmv47_35b_v81.py verify
  ```
- **Qwen3.6-35B-A3B (`Q4_K_M`, 40L)** / **Qwen3.5-4B** / **Qwen3-1.7B**:
  See `bench/bench_35b_40l_e2e.py`, `bench/bench_native_e2e_v81.py`, `bench/bench_35b_spec_real.py`, and `bench/bench_4b_spec_real.py`.

---

## Verified Snapshot (Snapdragon X2 Elite, Hexagon v81, Windows 11 ARM64)

| Model | Decode (`tg32` DSP / Host) | Native Prefill (`pp256`–`pp1024`) | Cross-Engine vs `llama.cpp` CPU |
|---|---|---|---|
| **Qwen3-1.7B** (`Q4_K_M`, 28L) | `77.5` / `76.2 tok/s` | `2,673 tok/s` (`pp256`) | `cos=0.9975`, `ΔPPL=0.42%`, `pf256 Top-1 MATCH` |
| **MiniCPM-V-4.7-35B-A3B** (`Q4_K_M`, 40L) | `38.0` / `37.4 tok/s` (peak `38.8`) | `627`–`633 tok/s` | `cos=0.9989`, `KL=0.0035`, `ΔPPL=0.36%`, `Top-1 98.6%` |

See [`reports/flagmega_hexagon_v81_report.html`](reports/flagmega_hexagon_v81_report.html) and [`reports/hexagon_v81_verification_report.md`](reports/hexagon_v81_verification_report.md) for full details.
