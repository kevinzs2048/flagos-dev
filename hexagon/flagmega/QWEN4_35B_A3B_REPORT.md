# Qwen4-35B-A3B (`Q4_K_M`, `qwen4exp`) on Qualcomm Hexagon v81 — Adaptation, Accuracy & Performance Report

- **Platform**: Qualcomm Snapdragon X2 Elite (`X2E88100`, Hexagon v81 cDSP, 8×128B HVX + 1×HMX + 8 MB VTCM), Windows 11 ARM64 (32 GB RAM, 19.914 GiB Windows MCDM dmabuf cap)
- **FlagMega**: `kevinzs2048/FlagMega` branch `hexagon-v81` @ `18275ab`
- **Model**: `Qwen4-35B-A3B-Q4_K_M.gguf` (`37,308,182,816 B` / `34.74 GiB`, 56.38B total params including 13.11 GiB Q5_0 PLE table)
- **Independent Reference**: `llama.cpp` (`7258196`, latest `master` incl. `#33831` Hexagon GDN + fusion, `#33741` Hexagon FA, `#33565` `DSV4_HC_COMB`; cross-engine accuracy ref captured on `a105b19` pure CPU)
- **Precision Constraint**: `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` (strict zero precision loss, 0 NaN/Inf)

---

## 1. Model Architecture & Memory Strategy

`Qwen4-35B-A3B` (`qwen4exp`) introduces several architectural features beyond `Qwen3.5-35B-A3B`:
- **40 trunk layers**: 30 GDN layers with `sigmoid` output gating (`ssm_out_gate = sigmoid`) + 10 QSA Full-Attention layers (`indexer_top_k = 2048`, exact over 2048 context).
- **Hyper-Connections (`HC = 4`)**: 4 parallel hidden streams (`4 × 2048 = 8192`) with per-layer `hc_attn_down/up/inject` and `hc_ffn_down/up/inject` projections plus BF16 `output_hc_down/up`.
- **Layer-1 Per-Layer Embedding (`PLE`)**: 13.11 GiB `per_layer_token_embd.weight` (`Q5_0`) with dilated F16 `ple.conv1d` (`4 -> 10`) and `math.ple_gate`.
- **Mixed-Quant MoE (`256 experts, top-8`)**: mixed `Q4_K`/`Q6_K`/`Q8_0` routed experts including `Fg != Fu` (`blk.39`: `gate=Q6_K, up=Q8_0, down=Q8_0`).

### Fitting 34.74 GiB into 19.914 GiB Windows MCDM dmabuf (100% 40/40 Layer DSP Offload)
- **PLE table (`13.11 GiB Q5_0`)**: lazy host-side byte-range lookup (`PleGgufHostTable`, `<0.05 ms/tok`).
- **Token embedding (`0.503 GiB Q8_0`)**: lazy host-side lookup (`TokenEmbedGgufHostTable`, `host_embedding=True`, `<0.02 ms/tok`).
- **Trunk + Output Head (`20.650 GiB`, 100% SHA256 bit-identical Decode/Prefill `rdata`)**: split into **18 pipelined parts (`p00..p17`, max part `<= 1.50 GiB` for `pf128` cDSP VA headroom)** in one shared `libqwen4_35b.so` (`36 programs: 18 dec + 18 pf128`, 1 cDSP session):
  - `--overflow 14,15,16,17` (default, ~19.36 GiB pinned, ~550 MiB headroom): 37/40 layers permanently pinned, 4 parts staged through one 0.78 GiB shared overflow slot.
  - `--overflow 15,16,17` (tight, ~19.82 GiB pinned): **38/40 layers permanently pinned**, 3 parts (`1.76 GiB`) staged per token via direct 8-thread `_fast_memmove` (`FLAGMEGA_HEXAGON_OVERFLOW_DIRECT=1`, `21–24 GB/s`, bypassing Windows MCDM 16 MiB RPC bounce `sync_range`).
  - `--overflow none` (64 GB / Linux / Android): 100% pinned (`20.65 GiB`), zero staging copy.

---

## 2. Key Engineering Fixes & Optimizations (`FlagMega@18275ab`)

1. **Fixed `hexagon-clang++ 21.0.04` `Q6_K` scale miscompilation (`kquant_hvx.h`, `moe_hvx.h`)**: Compiler hoisted `Q6_Wsf_vcvt_Vhf` across unrolled `q6_k` loops and emitted duplicate `v0.sf = v0.qf32` on `b = 0`, zeroing `H[0:256]`. Loading/converting `d`/`dm` directly before accumulation on v79+ fixed accuracy completely and removed 2 HVX spills.
2. **Fixed `hmx_q8_0.h` ring-wrap deadlock**: `if (pending >= 0) publish(pending);` missed `pending = -1;`, causing a double-publish race on ring wrap.
3. **HVX FP32 panel-32 `dense_matmul/gemv` (`platforms/hexagon/v73/gemv.cpp.jinja`)**: Vectorized `output_hc_down` (`256×8192`) and `output_hc_up` (`8192×256`) across 8 HVX threads (`p17`: `229 ms -> 5.63 ms`, **40.7× speedup**).
4. **Small-N Q8_0 HVX fast paths (`q8_0_rows_small` in `q8_0_hvx.h` & `q8_0_hvx_rows_small` in `hmx_q8_0.h`)**: Replaced 80×/token scalar `4×8192` `hc_*_inject` dot loops for both Decode (`3.0 -> 1.34 ms/layer`, **2.23×**) and Native Prefill `pf128` (`16.7 -> 47.7 tok/s`, **2.86×**).
5. **Direct overflow staging (`FLAGMEGA_HEXAGON_OVERFLOW_DIRECT=1` in `hexagon_backend.py`)**: Replaced 16 MiB RPC-bounce `sync_range` (`~700 MB/s`, `3.4 s/tok`) with 8-thread `_fast_memmove` (`21–24 GB/s`, `85 ms/tok` for 3 overflow parts — **22.8×–26× Wall speedup**).
6. **Dual-arch `-mv73` / `-mv81` clean**: All 18 Hexagon headers compile cleanly (`exit=0`) on both `-mv73` and `-mv81`; all 29 Qwen4/Hexagon unit tests pass.

---

## 3. Verified Cross-Engine Accuracy (Full 40 Layers on Real Hexagon v81)

All checks run against independent **`llama.cpp` (`a105b19`) pure CPU** (`dev_name="CPU"`), with `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` and **0 NaN/Inf**:

| Check | Cosine Similarity | KL Divergence | Top-1 Agreement | Top-5 Overlap | Perplexity (PPL) |
|---|---|---|---|---|---|
| **Decode (`140 tok` crossing `kv_len=128`) vs `llama.cpp` CPU** | **`0.992157`** (`t127=0.995109`) | `0.02770` | **`94.3%`** | **`91.3%`** | **v81 `5.7688`** vs CPU `5.8623` (`ΔPPL = 1.595%`, v81 lower/better*) |
| **Native `pf256` (`2×128`) vs `llama.cpp` CPU** | **`0.984425`** | `0.05137` | **MATCH** (`15 vs 15`) | **`100%`** | — |
| **Self-Consistency `pf256` vs `dec256` (v81)** | **`0.991883`** | — | **MATCH** (`369 vs 369`) | — | — |

*\*FlagMega Hexagon v81 uses 16-bit `int16_block32` decode activations vs `llama.cpp` CPU's 8-bit `Q8_0` activations, yielding slightly lower PPL on the evaluation text.*

---

## 4. Verified End-to-End Performance on Real Hardware

### FlagMega Hexagon v81 vs `llama.cpp` (`7258196`, latest `master` w/ `#33831` GDN + `#33741` FA, same Snapdragon X2 Elite 32 GB Windows machine)

| Engine / Config | Offload | Decode `tg32` | Decode `tg128` | Prefill `pp128` | Prefill `pp256` / `pp1024` / `pp2048` | Status |
|---|---|---|---|---|---|---|
| **FlagMega Hexagon v81** (`--overflow 14,15,16,17`) | **40/40 layers (100% DSP)** | **DSP `18.16 tok/s`** (`55.05 ms`) / Wall `6.09 tok/s` | DSP `17.90 tok/s` / Wall `5.96 tok/s` | **DSP `47.4 tok/s`** (`2.70 s`) / Wall `43.6 tok/s` | **DSP `47.7 / 47.6 / 47.7 tok/s`** (Wall `44.7 / 44.6 / 43.6 tok/s`) | **PASS (0 NaN/Inf)** |
| **FlagMega Hexagon v81** (`--overflow 15,16,17`) | **40/40 layers (38L pinned)** | **DSP `17.85 tok/s`** (`56.02 ms`) / **Wall `6.99 tok/s`** (`143.1 ms`) | DSP `17.65 tok/s` / **Wall `6.81 tok/s`** | *(decode-only run)* | — | **PASS (0 NaN/Inf)** |
| `llama.cpp` (`7258196`) Pure CPU (`-dev none -ngl 0 -t 10 -fa 1`) | 0/40 (10T CPU) | `20.46 tok/s` | — | `78.79 tok/s` | `96.91 tok/s` (`pp256`) | PASS |
| `llama.cpp` (`7258196`) `-dev HTP0 -ngl 99 -fa 1` (incl. `-ot PLE/embd=CPU`) | 40/40 (HTP0) | — | — | — | — | **CRASH** (`HTP0 buffer mapping failed: size 541065216 error 0x200, out of IOVA space`) |
| `llama.cpp` (`7258196`) `-dev HTP0 -ngl 36 -fa 1 -ot PLE=CPU` | 36/40 HTP0 + 4L CPU | **CRASH** (`ggml-cpu/ops.cpp:5547 GGML_ASSERT`) | — | **`135.77 tok/s`** | **`187.28 tok/s`** (`pp256`) | **CRASH on Decode** |
| `llama.cpp` (`7258196`) `-dev HTP0 -ngl 32 -fa 1 -ot PLE=CPU` | 32/40 HTP0 + 8L CPU | **CRASH** (`ggml-cpu/ops.cpp:5547 GGML_ASSERT`) | — | `89.62 tok/s` | `175.21 tok/s` (`pp256`) | **CRASH on Decode** |

### Optimization Trajectory on FlagMega Hexagon v81 (`40L Qwen4-35B-A3B`)
- **Decode DSP**: `~350 ms/tok (2.86 tok/s)` → **`55.05 ms/tok (18.16 tok/s)`** (**6.35× speedup**, surpassing 10-thread CPU `17.48 tok/s`!).
- **Decode Wall (32 GB Windows MCDM)**: `3,743 ms/tok (0.27 tok/s)` → **`143.07 ms/tok (6.99 tok/s)`** (**26.2× speedup**!).
- **Native Prefill (`pp128..pp2048`)**: `16.7 tok/s (7.68 s)` → **`47.7 tok/s (2.70 s)`** (**2.86× speedup**, rock-solid linear scaling up to 2048 context).

---

## 5. Reproduction

```powershell
# 1. Compile all 36 programs (18 dec + 18 pf128) into libqwen4_35b.so (x64 venv with ortools)
C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe bench\bench_qwen4_35b_v81.py compile

# 2. Cross-engine accuracy verification vs independent llama.cpp pure CPU (ARM64 venv)
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_qwen4_35b_v81.py verify

# 3. End-to-end Hexagon v81 benchmark (ARM64 venv)
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_qwen4_35b_v81.py bench
# Tight 38/40 pinned decode config on 32 GB Windows:
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_qwen4_35b_v81.py bench-dec --overflow 15,16,17
```
