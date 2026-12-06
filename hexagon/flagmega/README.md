# FlagMega Hexagon v81 — Verification, Benchmark & Dev Tooling

Development scripts, hardware verification suites, end-to-end benchmarks, microbenchmarks, profiling tools, Windows ARM64 FastRPC host/DSP adapters, and a complete environment reproduction guide for **FlagMega on Qualcomm Hexagon v81** (Snapdragon X2 Elite / `X2E88100`, 8×128B HVX + 1×HMX + 8 MB VTCM).

- **Companion compiler/runtime repo**: [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) (branch `hexagon-v81`, based on [`flagos-ai/FlagMega`](https://github.com/flagos-ai/FlagMega))
- **From-zero reproduction guide**: see **[`SETUP.md`](SETUP.md)**

---

## Directory Layout

```text
hexagon/flagmega/
├── README.md                 # Overview & quick start
├── SETUP.md                  # Complete from-scratch Windows 11 ARM64 environment setup & build guide
├── MINICPM5_15B_REPORT.md          # MiniCPM5-15B-A2.5B (Q4_K_M) adaptation, reproduction, perf & accuracy report
├── QWEN4_35B_A3B_REPORT.md         # Qwen4-35B-A3B (qwen4exp, Q4_K_M, 40L, 34.74 GiB) adaptation, accuracy & perf report
├── LONG_CONTEXT_OPTIMIZATION_REPORT.md # 1K/4K/8K long-context HVX/HMX/VTCM optimization & cross-engine verification report
├── requirements.txt                # Verified Python 3.11 ARM64 runtime dependencies
├── verify/              # 18/18 All-Op Golden Suite (vs PyTorch FP32) & cross-engine llama.cpp CPU verification
├── bench/               # End-to-end Decode/Prefill/Speculative/MTP benchmarks (Qwen3-1.7B, Qwen3.5-4B, Qwen3.6-35B, MiniCPM-V-4.7-35B)
├── microbench/          # Standalone C++/C HVX/HMX/UDMA kernel & DDR bandwidth microbenchmarks
├── tools/               # Artifact builders, Windows MCDM signing/packaging, profiling, GGUF & hybrid bridge utilities
├── win_host/            # Windows ARM64 FastRPC MCDM host/DSP sources + one-click build_win_host.ps1
└── reports/             # Executive HTML slide deck & detailed Hexagon v81 verification report
```

---

## Quick Start

> For full SDK installation, Windows test-signing certificate setup, Python ARM64 environment creation, and building `flagmega_hexagon_host.dll` + `libhexagon_buffer_runner_skel.so`, follow **[`SETUP.md`](SETUP.md)** first.

### 1. Build Windows Host DLL & DSP Skeleton
```powershell
powershell -ExecutionPolicy Bypass -File .\win_host\build_win_host.ps1 `
  -OutDir "C:\Users\<you>\fm-v81" `
  -FlagMegaRoot "C:\Users\<you>\FlagMega" `
  -HexagonSdkRoot "C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0" `
  -HexagonToolsRoot "C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools"
```

### 2. Core Verification Suites
- **All-Operator Golden Suite (18/18 vs PyTorch FP32)** (`verify/verify_all_ops_v81.py`):
  ```powershell
  python verify\verify_all_ops_v81.py build
  python verify\verify_all_ops_v81.py run
  ```
- **Cross-Engine Verification vs Independent `llama.cpp` Pure CPU** (`verify/verify_cross_engine_v81.py`):
  Compares full-model Decode (140 tokens crossing `kv_len=128`), Perplexity (ΔPPL), KL divergence, Top-1/Top-5 agreement, and native HMX Prefill (`pf256`) directly against independent `llama.cpp` pure CPU (`dev_name="CPU"`).

### 3. End-to-End Real Model Benchmarks
- **Qwen4-35B-A3B (`qwen4exp`, `Q4_K_M`, 40L, 34.74 GiB GGUF, 30 GDN-sigmoid + 10 QSA FullAttn, HC=4, 256E Top-8, 13.11 GiB Q5_0 PLE)**:
  ```powershell
  # 1. Compile 18-part 36-program libqwen4_35b.so (x64 venv)
  C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe bench\bench_qwen4_35b_v81.py compile
  # 2. Cross-Engine Verify & End-to-End Benchmark on Hexagon v81 (ARM64 venv)
  C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_qwen4_35b_v81.py verify
  C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_qwen4_35b_v81.py bench
  ```
  See **[`QWEN4_35B_A3B_REPORT.md`](QWEN4_35B_A3B_REPORT.md)** for full architecture notes, bug fixes, HVX/HMX/overflow optimizations, and verified accuracy/benchmark results vs `llama.cpp` CPU/HTP0.
- **MiniCPM5-15B-A2.5B (`Q4_K_M`, 28L, 9.12 GB, 1 Dense + 27 MoE `160E` Top-16 + Un-gated Shared, `32Q/2KV`)**:
  ```powershell
  # 1. Compile (x64 venv with ortools)
  C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe bench\bench_minicpm5_15b_v81.py compile
  # 2. Benchmark & Cross-Engine Verify on Hexagon v81 (ARM64 venv)
  C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_minicpm5_15b_v81.py bench
  C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_minicpm5_15b_v81.py verify
  ```
  See **[`MINICPM5_15B_REPORT.md`](MINICPM5_15B_REPORT.md)** for full architecture notes, code changes, reproduction steps, and verified benchmark/accuracy results.
- **MiniCPM-V-4.7-35B-A3B (`Q4_K_M`, 40L, 21.16 GB, 256E MoE + 30 GDN + 10 FullAttn)**:
  ```powershell
  python bench\bench_minicpmv47_35b_v81.py compile
  python bench\bench_minicpmv47_35b_v81.py bench
  python bench\bench_minicpmv47_35b_v81.py verify
  ```
- **Qwen3.6-35B-A3B (`Q4_K_M`, 40L)** / **Qwen3.5-4B** / **Qwen3-1.7B**:
  See `bench/bench_35b_40l_e2e.py`, `bench/bench_native_e2e_v81.py`, `bench/bench_35b_spec_real.py`, and `bench/bench_4b_spec_real.py`.

---

## Verified Snapshot (Snapdragon X2 Elite, Hexagon v81, Windows 11 ARM64, `FlagMega@c559379`)

| Model | Decode (`tg32` DSP `@0 / @4K / @8K`) | Long-Context Prefill (`pp1024 / pp4096 / pp8192`) | Cross-Engine vs `llama.cpp` Pure CPU |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4exp`, `Q4_K_M`, 40L, `PF128`) | **`21.01 tok/s`** DSP (Wall **`8.61 tok/s`** w/ 38L pinned) | **`248.8 / 248.9 tok/s`** DSP (Wall **`203.6 / 183.4 tok/s`** `pp1024/pp2048`, **beats `llama.cpp@7258196` HTP0 on all lengths!**) | `cos=0.9922`, `KL=0.0218`, `PPL=5.73` (< CPU `5.86`), `pf256` `cos=0.9908`, Top-1 **MATCH**, Top-5 **100%** |
| **Qwen3-1.7B** (`Q4_K_M`, 28L, `PF512`) | `88.2 / 59.3 / 44.6 tok/s` | `2,538.4 / 2,362.8 / 2,131.1 tok/s` (`2.12×` 8K speedup) | `pp4096 KL=0.00000`, Top-1 **MATCH**, **16/16** exact greedy @ 4K |
| **MiniCPM5-15B-A2.5B** (`Q4_K_M`, 28L, `PF512`) | `54.8 / 45.4 / 42.2 tok/s` | `1,054.0 / 981.9 / 891.0 tok/s` (**+34.4% ~ +38.1%** vs `llama.cpp` HTP0) | `pp4096 KL=0.00003`, Top-1 **MATCH**, **16/16** exact greedy @ 4K |
| **Qwen3.5-4B** (`Q4_K_M`, 32L Hybrid GDN, `PF256`) | `35.8 / 33.6 / 32.0 tok/s` | `1,355.9 / 1,334.3 / 1,302.7 tok/s` (`-3.5%` 512→8K drop) | `pp4096 KL=0.00037`, Top-1 **MATCH**, **16/16** exact greedy @ 4K |
| **MiniCPM-V-4.7-35B-A3B** (`Q4_K_M`, 40L) | `38.0 tok/s` (`@0`, peak `38.8`) | `627`–`633 tok/s` (`pp256`) | `cos=0.9989`, `KL=0.0035`, `ΔPPL=0.36%`, `Top-1 98.6%` |

See [`LONG_CONTEXT_OPTIMIZATION_REPORT.md`](LONG_CONTEXT_OPTIMIZATION_REPORT.md), [`MINICPM5_15B_REPORT.md`](MINICPM5_15B_REPORT.md), [`reports/flagmega_hexagon_v81_report.html`](reports/flagmega_hexagon_v81_report.html), and [`reports/hexagon_v81_verification_report.md`](reports/hexagon_v81_verification_report.md) for full details.
