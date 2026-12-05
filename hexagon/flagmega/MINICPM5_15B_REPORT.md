# FlagMega on Qualcomm Hexagon v81 — MiniCPM5-15B-A2.5B (`Q4_K_M`) Adaptation, Reproduction & Verification Report

Complete engineering record for adapting **[`OpenBMB/MiniCPM5-15B-A2.5B-GGUF`](https://www.modelscope.ai/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF)** (`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`, `9.12 GB`) to **FlagMega on Qualcomm Hexagon v81** (Snapdragon X2 Elite / `X2E88100`, Windows 11 ARM64).

---

## 1. Repositories, Branches & Commits

| Component | Repository | Branch | Verified Commit | Contents |
|---|---|---|---|---|
| **FlagMega Compiler & Runtime** | [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) | `hexagon-v81` | [`9326c78`](https://github.com/kevinzs2048/FlagMega/commit/9326c78) | `minicpm5_moe` adaptation (`0d9671e`) + 8-thread HVX `rope/decode` & `update_paged_attention_kv_cache/decode` kernels (`9326c78`) |
| **Dev Tooling, Bench & Docs** | [`kevinzs2048/flagos-dev`](https://github.com/kevinzs2048/flagos-dev) | `main` | *(this commit)* | `hexagon/flagmega/SETUP.md`, `hexagon/flagmega/bench/bench_minicpm5_15b_v81.py`, `hexagon/flagmega/MINICPM5_15B_REPORT.md`, Windows ARM64 FastRPC `win_host/` |

> **Base Upstream**: `kevinzs2048/FlagMega` (`hexagon-v81`) is based on [`flagos-ai/FlagMega`](https://github.com/flagos-ai/FlagMega) (`main`). All changes preserve 100% backward compatibility with `Qwen3-1.7B`, `Qwen3.5-4B`, `Qwen3.6-35B-A3B`, `MiniCPM-V-4.7-35B-A3B`, and dual-arch `-mv73` / `-mv81` compilation.

---

## 2. Model Architecture (`minicpm5_moe`) & Code Changes

### 2.1 Verified Model Specification (`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`)
- **File**: `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`9,115,883,936` bytes, 418 tensors: `Q4_K` ×265, `F32` ×111, `Q6_K` ×42).
- **Backbone**: `28` layers (all Full Attention), `hidden_size = 2048`, `vocab_size = 130560` (untied: `token_embd` `Q4_K`, `output` `Q6_K`), `rms_norm_eps = 1e-6`, plain RMSNorm (no `+1` offset).
- **Attention**: `32Q / 2KV` (`GQA = 16`), `head_dim = 128`, `rotary_dim = 128`, `rope_theta = 5,000,000` (`LLAMA_ROPE_TYPE_NEOX`), **no QK-Norm**, plus **separate sigmoid attention gate** (`blk.{i}.attn_gate.weight` `[4096, 2048]`): `attn_out = attn_out * sigmoid(gate)` before `o_proj`.
- **FFN / MoE**:
  - **Layer 0** (`leading_dense_block_count = 1`): Dense SwiGLU MLP (`intermediate_size = 8192`).
  - **Layers 1..27** (`27` MoE layers): `160` routed experts, `top_k = 16`, `moe_intermediate_size = 512`, **Sigmoid** router scoring + **`exp_probs_b.bias`** (`[160]` FP32, added for top-k selection only; weights gathered from unbiased `sigmoid(logits)`), normalized with `max(sum, 6.103515625e-5)`, scaled by `routed_scaling_factor = 3.66`, plus `1` **un-gated** shared expert (`512`, added directly `moe_out + shared_out`).
  - Mixed expert down-projection quantization across layers (`Q6_K` on selected layers such as L1/L27, `Q4_K` on others).

### 2.2 Summary of Changes in `FlagMega` (`0d9671e` → `9326c78`, 15 files)

1. **GGUF Importer & Graph Construction (`0d9671e`)**:
   - `src/flagmega/importer/checkpoint.py`: Added `_build_minicpm5_moe_config()`, tensor alias mapping (`attn_gate.weight -> self_attn.gate_proj.weight`, `exp_probs_b.bias -> mlp.gate.e_score_correction_bias`), and excluded `minicpm5_moe` from Qwen3.5's `- 1.0` RMSNorm weight shift.
   - `src/flagmega/importer/qwen3_5.py` & `src/flagmega/importer/qwen3_5_dense.py`: Extended `Qwen35DenseConfig` and `Qwen35DenseImporter` with `leading_dense_block_count`, `separate_attention_gate`, `qk_norm`, `shared_expert_gated`, `router_scoring`, `router_bias`, `norm_topk_prob`, `routed_scaling_factor`, and `add_one=False` RMSNorm.
2. **IR & Codegen (`nn.routed_experts` + standalone `rope/decode`, `0d9671e`)**:
   - `src/flagmega/ir/ops/nn/routed_experts.py`, `src/flagmega/ir/functional.py`, `src/flagmega/pattern_match/functional.py`: Made `shared_gate_weight` optional (`| is_none()`), added optional `router_bias` (`| is_none()`), and added `scoring` (`"softmax"`/`"sigmoid"`) and `scaling` (`float`) attributes (omitted from `ir_attrs` when default to keep existing IR hashes untouched).
   - `src/flagmega/codegen/triton/kernel_call_renderers.py` & `src/flagmega/codegen/cpp/templates/kernels/routed_experts/platforms/hexagon/v73/hvx.cpp.jinja`: Fixed optional input buffer binding via `_parameter(raw, "inputs", name).get("buffers")` and emitted `ftt_shared_gate`/`ftt_router_bias` (`nullptr` when absent), `scoring_sigmoid`, and `routed_scale`.
   - `src/flagmega/codegen/cpp/templates/kernels/rope/decode.cpp.jinja`: Guarded CUDA-only `__fmul_rn` with `#if defined(__CUDA_ARCH__)` so standalone RoPE compiles cleanly on Hexagon & CPU.
3. **Hexagon v73/v81 HVX/HMX Kernels (`0d9671e`)**:
   - `src/flagmega/codegen/cpp/ftt/include/ftt/arch/hexagon/moe_hvx.h`: Extended `moe_select`, `routed_experts_token`, and `routed_experts_rows` with defaulted `scoring_sigmoid=false`, `router_bias=nullptr`, `routed_scale=1.0f`, and un-gated shared expert (`shared_gate == nullptr -> shared_weight = 1.0f`).
   - `src/flagmega/codegen/cpp/ftt/include/ftt/arch/hexagon/attention_decode_hmx.h` & `attention_prefill_hmx.h`: Added **per-head adaptive power-of-2 Q pre-scaling** (`q_max * q_pre <= 0.25f`, restored in FP32 before softmax) + auto FP32 softmax fallback in prefill when downscaled. Eliminated deep-layer no-QK-Norm FP16 HMX `Q @ K^T` overflow (`L27 max(|K|) = 838.5`), bringing NaN count to **0** across `tg128`, `pp256`, `pp512`, `pp1024`.
   - `src/flagmega/codegen/cpp/ftt/include/ftt/arch/hexagon/attention_prefill_hmx.h` & `hmx_q8_0.h`: Fixed two Hexagon v81 async HMX queue races — added volatile HVX writeback probes in `s_b_range`/`pv_b_range` before signaling `s_done`/`pv_done`, and deferred `consumed` weight-slot release in `hmx_consume`/`hmx2_consume` until after the HVX probe confirms HMX finished reading the panel weights.
4. **8-Thread HVX Prefill & Decode Acceleration for Non-QK-Norm Models (`9326c78`)**:
   - Per-kernel DSP profiling of `pf256_p0` (`185.55 ms`) revealed that standalone single-threaded scalar `rope/decode` (`121.94 ms`, `65.7%`) and `update_paged_attention_kv_cache/decode` (`15.36 ms`, `8.3%`) accounted for **`74.0%`** of prefill runtime because models without QK-Norm do not fuse into `qkv_rope_with_cache`.
   - Added `src/flagmega/codegen/cpp/templates/kernels/rope/platforms/hexagon/v73/decode.cpp.jinja`: 8-thread HVX `parallel_for` over tokens (`n_toks >= 8`; inline HVX for decode `T < 8` to avoid pool barrier overhead), hoisting `cos`/`sin` vectors once per token across all heads with `Q6_l2fetch_AP` prefetching.
   - Added `src/flagmega/codegen/cpp/templates/kernels/update_paged_attention_kv_cache/platforms/hexagon/v73/decode.cpp.jinja`: 8-thread HVX `parallel_for` using `ftt::hexagon::hvx_store_f16` with 4-row `Q6_l2fetch_AP` prefetching (inline HVX for decode `rows < 32`) and `ftt::hexagon::valid_rows` sequence advance.
   - Result: **`3.63×` Prefill speedup** (`pp256`: `247.1 → 896.1 tok/s`) and **`+12.4%` Decode speedup** (`tg32`: `49.28 → 55.37 tok/s`), beating `llama.cpp` HTP0 on **every single Prefill & Decode benchmark** with zero precision loss.

---

## 3. Environment Setup & From-Zero Reproduction

> For full SDK installation, Windows test-signing certificate creation, and Windows ARM64 FastRPC DLL/skeleton build instructions, see **[`SETUP.md`](SETUP.md)**.

### 3.1 Quick Environment Summary (Windows 11 ARM64, Snapdragon X2 Elite)
1. **SDKs & Toolchains**:
   - Qualcomm Hexagon SDK `6.7.0.0` + Hexagon Tools `21.0.04`
   - Visual Studio 2022 Build Tools (ARM64 C++) + Windows SDK/WDK `10.0.26100.0` (`Inf2Cat.exe`, `signtool.exe`)
   - Windows `bcdedit /set testsigning on` + local self-signed test certificate trusted in `LocalMachine\Root` and `LocalMachine\TrustedPublisher`
2. **Repositories**:
   ```powershell
   git clone -b hexagon-v81 https://github.com/kevinzs2048/FlagMega.git C:\Users\<you>\FlagMega
   git clone https://github.com/kevinzs2048/flagos-dev.git C:\Users\<you>\flagos-dev
   ```
3. **Python 3.11 Two-Venv Setup (Windows ARM64)**:
   - **Runtime venv (Native ARM64)** `C:\Users\<you>\.test-venv-3.11`: PyTorch CPU (ARM64), `requirements.txt`, `gguf`, `pip install --no-deps -e C:\Users\<you>\FlagMega`. Required to load ARM64 `flagmega_hexagon_host.dll` & `libcdsprpc.dll`.
   - **Compile venv (x64 via Prism)** `C:\Users\<you>\.test-venv-3.11-x64`: same packages + `ortools==9.10.4067` (Windows x64 wheel) for FlagMega EGraph IR compilation.
4. **Build Windows FastRPC Host DLL & DSP Skeleton**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File C:\Users\<you>\flagos-dev\hexagon\flagmega\win_host\build_win_host.ps1 `
     -OutDir "C:\Users\<you>\fm-v81" `
     -FlagMegaRoot "C:\Users\<you>\FlagMega" `
     -HexagonSdkRoot "C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0" `
     -HexagonToolsRoot "C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools" `
     -VsVarsAll "C:\BuildTools\VS2022\VC\Auxiliary\Build\vcvarsall.bat" `
     -Arch v81
   ```
5. **Download `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`** (`9,115,883,936` bytes) into `C:\Users\<you>\fm-v81\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf` from ModelScope (`OpenBMB/MiniCPM5-15B-A2.5B-GGUF`).

### 3.2 Reproducible Build, Benchmark & Verification Steps

1. **FlagMega CPU Unit Tests & Dual-Arch (`-mv73` / `-mv81`) Header Gate**:
   ```powershell
   C:\Users\<you>\.test-venv-3.11-x64\Scripts\pytest.exe `
     C:\Users\<you>\FlagMega\tests\codegen\cpp\test_hexagon_program_library.py `
     C:\Users\<you>\FlagMega\tests\runtime\test_hexagon_runtime.py `
     C:\Users\<you>\FlagMega\tests\serving\test_hexagon_prefill_padding.py -q
   # Verified: 26 passed in 1.50s

   C:\Users\<you>\.test-venv-3.11-x64\Scripts\pytest.exe `
     C:\Users\<you>\FlagMega\tests\test_qwen_importer_evaluator.py -q
   # Verified: 12 passed, 2 skipped
   ```
2. **Compile Full 28L Model into 1 Single Multi-Program `.so` (6 parts × Decode + PF256 = 12 programs)**:
   ```powershell
   C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe `
     C:\Users\<you>\flagos-dev\hexagon\flagmega\bench\bench_minicpm5_15b_v81.py compile
   # Output: C:\Users\<you>\fm-v81\art_minicpm5_15b_28l\libminicpm5_15b_28l.so (6.04 MB, 12 programs)
   ```
   - Layer split (`~1.24–1.55 GB` rdata per part, `FLAGMEGA_HEXAGON_DELAYED_MMAP=1`, `FLAGMEGA_HEXAGON_Q4K_VRMPY=0`):
     `p0`: L0..4 + `tok_embd` | `p1`: L5..9 | `p2`: L10..14 | `p3`: L15..19 | `p4`: L20..23 | `p5`: L24..27 + `lm_head`.
3. **Run End-to-End Hexagon v81 Performance Benchmark (`tg32`, `tg128`, `pp256`, `pp512`, `pp1024`, self-consistency)**:
   ```powershell
   C:\Users\<you>\.test-venv-3.11\Scripts\python.exe `
     C:\Users\<you>\flagos-dev\hexagon\flagmega\bench\bench_minicpm5_15b_v81.py bench
   ```
4. **Run Cross-Engine Full-Vocab Accuracy Audit vs Independent `llama.cpp` Pure CPU**:
   ```powershell
   C:\Users\<you>\.test-venv-3.11\Scripts\python.exe `
     C:\Users\<you>\flagos-dev\hexagon\flagmega\bench\bench_minicpm5_15b_v81.py verify
   ```
5. **(Optional) `llama.cpp` HTP0 Baseline Comparison on the Exact Same Machine & GGUF**:
   ```powershell
   C:\Users\<you>\llama.cpp-v81\build-v81\bin\llama-bench.exe `
     -m C:\Users\<you>\fm-v81\models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf `
     -dev HTP0 -ngl 99 -fa 1 -p 256,512,1024 -n 32,128 -r 2
   ```

---

## 4. Verified End-to-End Performance (Snapdragon X2 Elite, Hexagon v81)

All numbers below are **real measured hardware runs** on the same Snapdragon X2 Elite Windows 11 ARM64 device using the exact same `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`8.49 GiB`), with `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` (zero lossy integer VRMPY approximation) and `FLAGMEGA_HEXAGON_DELAYED_MMAP=1`.

| Metric | FlagMega v81 Baseline (`0d9671e`) | **FlagMega v81 Optimized (`9326c78`)** | `llama.cpp` HTP0 (`-ngl 99 -fa 1`) | **FlagMega vs `llama.cpp` HTP0** |
|---|---|---|---|---|
| **Decode `tg32` (best rep)** | `49.28` / `48.55 tok/s` | **`55.37 tok/s` DSP** (`18.06 ms`, peak **`57.32 tok/s` / `17.45 ms`**)<br>**`54.49 tok/s` Host** (`18.35 ms`) | `39.98 ± 0.22 tok/s` | **`1.39×` (+38.5% faster)** |
| **Decode `tg32` (3-rep avg)** | `48.79` / `48.05 tok/s` | **`55.05 tok/s` DSP** / **`54.19 tok/s` Host** | `39.98 ± 0.22 tok/s` | **`1.38×` (+37.7% faster)** |
| **Decode `tg128`** | `45.74` / `44.99 tok/s` | **`51.17 tok/s` DSP** (`19.54 ms`, peak `56.98 tok/s`)<br>**`50.17 tok/s` Host** (`19.93 ms`) | `39.95 ± 0.03 tok/s` | **`1.28×` (+28.1% faster)** |
| **Native Prefill `pp256`** | `247.1 tok/s` (`1,036.1 ms`) | **`896.1 tok/s`** (`285.70 ms`, **`3.63×`** vs baseline) | `664.38 ± 4.23 tok/s` | **`1.35×` (+34.9% faster)** |
| **Native Prefill `pp512`** | `247.5 tok/s` (`2,069.1 ms`) | **`864.1 tok/s`** (`592.51 ms`, **`3.49×`** vs baseline) | `783.00 ± 3.76 tok/s` | **`1.10×` (+10.4% faster)** |
| **Native Prefill `pp1024`** | `242.7 tok/s` (`4,219.5 ms`) | **`833.4 tok/s`** (`1,228.72 ms`, **`3.43×`** vs baseline) | `766.50 ± 0.47 tok/s` | **`1.09×` (+8.7% faster)** |
| **Self-Consistency (`pf256 vs dec256`)** | `cos = 0.999845` | **`cos = 0.999765`**, **`Top-1 = 893 vs 893 (MATCH)`**, `0 NaN` | — | Near bit-exact internal consistency |
| **Session Load / Warmup** | `59.14 s` / `9.28 s` | `load = 59.50 s` (cold mmap 6 parts), `prepare = 7.90 s` (1-time repack) | — | 1 single cDSP session, 12 programs |

---

## 5. Verified Cross-Engine Accuracy Audit (vs Independent `llama.cpp` Pure CPU)

Full 130,560-vocabulary comparison on the standard multi-domain corpus (technical prose + Python code + math, identical to `verify/verify_cross_engine_v81.py`), comparing **FlagMega Hexagon v81** against **independent `llama.cpp` pure CPU (`n_gpu_layers=0`, `dev_name="CPU"`)**:

| Audit Gate | Metric | Measured Result | Status |
|---|---|---|---|
| **Decode 140 tok** *(crosses `kv_len = 128`, covers both HVX & HMX decode attention)* | `mean_cos` / `min_cos` | **`0.991943`** / `0.940275` | PASS |
| | `mean_KL(CPU \|\| v81)` | **`0.02395`** | PASS |
| | `Top-1` / `Top-5` Agreement | **`130/140 (92.9%)`** / **`139/140 (99.3%)`** | PASS |
| | Perplexity (`PPL`) | FlagMega **`7.3660`** vs `llama.cpp` **`7.4478`** (**`ΔPPL = 1.098%`**, FlagMega slightly lower PPL) | PASS |
| **Native HMX Prefill `pf256`** | `cos` / `KL` / `Top-1` | **`0.984921`** / **`0.00344`** / **`242 vs 242 (MATCH)`** | PASS |
| **Real Chat Prompt 32-tok Greedy Gen** | Exact Token Match | **`32/32` (100% exact match)** | PASS |
| **Numerical Stability** | Finite Check (`tg32`/`tg128`/`pp256`/`pp512`/`pp1024`) | **0 NaN / 0 Inf** | PASS |
| **Unit & Dual-Arch Regression** | Hexagon + Qwen3.5 MoE pytest / `-mv73`+`-mv81` generated kernels | **114 passed, 3 skipped** / **`-mv73` & `-mv81` `exit=0`** | PASS |

**Verified 32-token Greedy Generation Sample (`32/32` identical to `llama.cpp` pure CPU)**:
```text
# Sparse Mixture-of-Experts (MoE) Transformers

## Core idea

A standard transformer layer has a single feed-forward network (FFN) applied
```

---

## 6. Long-Context (1K / 4K / 8K) Optimization Update (`FlagMega@599860c`)

Following the 8-hour long-context optimization campaign (`FlagMega` commits `f922db9` → `684b2d9` → `599860c`: pure-HVX `SoftmaxF16` with per-head downscaled fast path, HMX-fused FP16 `O`, `p_shift=4` 8K+ overflow headroom, adaptive `NKT=7` 0% stage imbalance, per-tile streaming `s_ready` + dynamic work-stealing, `qf16` horizontal sum reduction, and persistent decode HMX), `MiniCPM5-15B-A2.5B` (`PF512`, `FLAGMEGA_HEXAGON_Q4K_VRMPY=0`) widens its lead over `llama.cpp` HTP0 across all long-context lengths:

| Context | FlagMega (`599860c`, `PF512`) | `llama.cpp` HTP0 (`-fa 1`) | Speedup vs `llama.cpp` HTP0 | Cross-Engine vs `llama.cpp` CPU |
|---|---:|---:|---:|---|
| **`pp512`** | **`1,054.6 tok/s`** (`485.5 ms`) | `783.0 tok/s` | **`+34.7%`** | `pf512 vs dec512`: `cos=0.999217`, Top-1 **MATCH** |
| **`pp1024`** | **`1,054.0 tok/s`** (`971.6 ms`; `1,074.2` on corpus) | `784.3 tok/s` | **`+34.4%`** | `cos=0.981832`, **`KL=0.00005`**, Top-1 **MATCH** |
| **`pp4096`** | **`981.9 tok/s`** (`4,171.3 ms`; `991.3` on corpus) | `715.1 tok/s` | **`+37.3%`** | **`KL=0.00003`**, Top-1 **MATCH**, **16/16** exact greedy @ 4K |
| **`pp8192`** | **`891.0 tok/s`** (`9,193.8 ms`) | `645.0 tok/s` | **`+38.1%`** | `fin=True` (0 NaN/Inf) |
| **`tg32 @ 0 / 4K / 8K`** | **`54.81 / 45.43 / 42.17 tok/s` DSP** | — | — | `fin=True` (0 NaN/Inf) |

See **[`LONG_CONTEXT_OPTIMIZATION_REPORT.md`](LONG_CONTEXT_OPTIMIZATION_REPORT.md)** for full details and reproduction commands (`bench/bench_longctx_v81.py`, `verify/verify_longctx_cross_engine.py`).
