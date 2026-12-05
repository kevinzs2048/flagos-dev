# FlagMega on Qualcomm Hexagon v81 — Long-Context (1K / 4K / 8K) Optimization Report

Complete 8-hour hardware engineering record for long-context Prefill (`pp1024`, `pp4096`, `pp8192`) and long-context Decode (`tg32 @ kv=0 / 4096 / 8192`) optimization on **Qualcomm Hexagon v81** (Snapdragon X2 Elite / `X2E88100`, 8×128B HVX + 1×HMX + 8 MB VTCM, Windows 11 ARM64).

---

## 1. Repositories, Branches & Verified Commits

| Component | Repository | Branch | Verified Commit | Contents |
|---|---|---|---|---|
| **FlagMega Compiler & Runtime** | [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) | `hexagon-v81` | [`599860c`](https://github.com/kevinzs2048/FlagMega/commit/599860c) | Iter 1–6A long-context HVX/HMX/VTCM optimizations (`f922db9` → `684b2d9` → `599860c`) |
| **Benchmarks, Cross-Engine Verify & Docs** | [`kevinzs2048/flagos-dev`](https://github.com/kevinzs2048/flagos-dev) | `main` | *(this commit)* | `bench/bench_longctx_v81.py`, `verify/verify_longctx_cross_engine.py`, `LONG_CONTEXT_OPTIMIZATION_REPORT.md` |

- **Strict Accuracy & Compatibility Constraints**:
  - `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` enforced throughout (zero accuracy loss, **0 NaN/Inf** across all lengths).
  - Dual-arch `-mv73` and `-mv81` clean compilation across all **18/18** Hexagon headers (`exit=0`).
  - Hexagon unit test suite: **`26 passed in 1.67s`**.

---

## 2. Final End-to-End Performance Summary (Hexagon v81, `FlagMega@599860c`)

All benchmarks measured on Snapdragon X2 Elite (`X2E88100`, Windows 11 ARM64) using `bench/bench_longctx_v81.py` (8K+ paged KV cache `33×256` blocks) and compared against `llama.cpp` HTP0 (`-dev HTP0 -ngl 99 -fa 1 -p 1024,4096,8192 -n 0 -r 1`) on the exact same `.gguf` files.

### 2.1 Long-Context Prefill (`pp512 / pp1024 / pp4096 / pp8192`, tok/s)

| Model (`Q4_K_M`) | Chunk | `pp512` | `pp1024` | `pp4096` | `pp8192` | `llama.cpp` HTP0 (`1K / 4K / 8K`) | Campaign Gain / Comparison |
|---|---|---:|---:|---:|---:|---|---|
| **Qwen3-1.7B** (28L Dense Full-Attn, QK-Norm, `16Q/8KV`, `D=128`) | `PF512` | **2,537.7** | **2,538.4** | **2,362.8** | **2,131.1** | 6,888.3 / 4,912.2 / 3,249.0 | **`pp8192`: 2.12× (+111.7%)** vs campaign baseline (`1,006.8 tok/s`); 8K attention **5.73×+** faster (`642.7 → <105 ms`) |
| **MiniCPM5-15B-A2.5B** (28L Full-Attn + 27 MoE `160E Top-16`, No QK-Norm, `32Q/2KV`, `D=128`) | `PF512` | **1,054.6** | **1,054.0** | **981.9** | **891.0** | 784.3 / 715.1 / 645.0 | **Beats `llama.cpp` HTP0 across ALL lengths: +34.4% (1K) / +37.3% (4K) / +38.1% (8K)**; `pp8192` **+64.0%** vs Iter 3 (`543.2`) |
| **Qwen3.5-4B** (32L Hybrid `24 GDN + 8 Full-Attn`, `16Q/4KV`, `D=256`) | `PF256` | **1,350.1** | **1,355.9** | **1,334.3** | **1,302.7** | 3,142.1 / 3,169.3 / 2,903.5 | **+11.9% ~ +13.1%** vs `PF512` (`1,213 / 1,186 / 1,152`); only **-3.5% drop** from 512 to 8K! |

### 2.2 Long-Context Decode (`tg32 @ kv=0 / 4096 / 8192`, DSP tok/s)

| Model (`Q4_K_M`) | `tg32 @ kv=0` | `tg32 @ kv=4096` | `tg32 @ kv=8192` | Finite (`0 NaN/Inf`) |
|---|---:|---:|---:|---|
| **Qwen3-1.7B** | **88.23 tok/s** (`11.33 ms`) | **59.32 tok/s** (`16.86 ms`) | **44.55 tok/s** (`22.45 ms`) | `True` |
| **MiniCPM5-15B-A2.5B** | **54.81 tok/s** (`18.24 ms`) | **45.43 tok/s** (`22.01 ms`) | **42.17 tok/s** (`23.71 ms`) | `True` |
| **Qwen3.5-4B** (Hybrid GDN) | **35.81 tok/s** (`27.93 ms`) | **33.56 tok/s** (`29.80 ms`) | **31.96 tok/s** (`31.29 ms`) | `True` |

---

## 3. Accuracy & Cross-Engine Verification (`FlagMega@599860c`)

### 3.1 Self-Consistency (`Prefill` vs Token-by-Token `Decode`, `bench_longctx_v81.py`)

| Model | Comparison | Logits Cosine | Top-1 Token | Finite |
|---|---|---:|---|---|
| **Qwen3-1.7B** | `pf512` vs `dec512` | **`0.999993`** | `220 vs 220` (**MATCH**) | `True` |
| **Qwen3.5-4B** | `pf256` vs `dec256` | **`0.999929`** | `197 vs 197` (**MATCH**) | `True` |
| **MiniCPM5-15B-A2.5B** | `pf512` vs `dec512` | **`0.999217`** | `130073 vs 130073` (**MATCH**) | `True` |

### 3.2 Cross-Engine Verification vs Independent `llama.cpp` Pure CPU (`verify_longctx_cross_engine.py`)

Verified on real multi-domain technical prose + Python code + math corpus repeated to 1,024 and 4,096 tokens against independent `llama.cpp` pure CPU (`n_gpu_layers=0`, exact same `.gguf`, exact same token IDs):

| Model | `pp1024` Speed | `pp1024` vs CPU (`cos / KL / Top-1`) | `pp4096` Speed | `pp4096` vs CPU (`KL / Top-1 / Top-5`) | **16-Step Greedy Decode @ `kv=4096`** |
|---|---:|---|---:|---|---|
| **Qwen3-1.7B** (`PF512`) | **2,549.4 tok/s** | `cos=0.999125` / **`KL=0.00000`** / **MATCH** (`8390`) | **2,348.6 tok/s** | **`KL=0.00000`** / **MATCH** (`11`) / `100%` | **`16/16` EXACT MATCH** (`exact_prefix=16/16`) |
| **Qwen3.5-4B** (`PF256`) | **1,358.9 tok/s** | `cos=0.903463` / `KL=0.00587` / **MATCH** (`7772`) | **1,337.6 tok/s** | **`KL=0.00037`** / **MATCH** (`283`) / `80%` | **`16/16` EXACT MATCH** (`exact_prefix=16/16`) |
| **MiniCPM5-15B-A2.5B** (`PF512`) | **1,074.2 tok/s** | `cos=0.981832` / **`KL=0.00005`** / **MATCH** (`32151`) | **991.3 tok/s** | **`KL=0.00003`** / **MATCH** (`42`) / `60%` | **`16/16` EXACT MATCH** (`exact_prefix=16/16`) |

**48 / 48 (`100%`) exact token-for-token greedy decode match at `kv=4096` across all three models!**

---

## 4. Key Engineering Optimizations & Root-Cause Fixes

### 4.1 Prefill HMX Attention (`attention_prefill_hmx.h`) — `5.73×+` 8K Speedup
1. **Pure-HVX `SoftmaxF16` + HMX-Fused `O = diag(c)·O_prev + P·V`** (`f922db9`):
   - Eliminated scalar `lane0()`/`expf()` and scalar VTCM L1D coherency hazards by keeping `m/l/c` in pure HVX VTCM vectors, baking `log2(e)` into Q pre-scale, using v81 `Q6_Vh_equals_Vhf_rnd` 4-way `hvx_exp2_f16_x4`, and scattering `diag(c)` directly into VTCM via `Q6_vscatter_QRMVhV` so HMX fuses `O` accumulation in FP16 ping-pong (eliminating the HVX `ou_b` pass completely).
   - **8K FP16 `O` Overflow Fix (`p_shift = 4`)**: At `kvlen > 2048`, folded `2^(-4)` scaling directly into `hvx_exp2_f16` constant (`0x1400 - (p_shift << 10)`) and restored `+p_shift * ln(2)` at writeback — zero extra cycles, **16× FP16 `O` headroom** up to 32K+ context (`min_cos=1.000000` on 8K adversarial overflow test).
   - **Per-Head Downscaled Fast Path (`MiniCPM5-15B`)**: Enabled `SoftmaxF16` even for non-QK-Norm downscaled heads via per-head power-of-2 `head_post_scale` in HVX (`-44%` attention time on `MiniCPM5-15B`).
2. **Adaptive `NKT=14/7` + Per-Tile Streaming `s_ready` + Dynamic Work-Stealing** (`684b2d9`):
   - `NKT=8` across 7 workers caused a `2.0×` stage imbalance (`w=6` staged 2 tiles while `w=0..5` staged 1). Adaptive `NKT=14` (`BC=448`, exact 2 tiles/worker, `-43%` blocks for `Qwen3-1.7B` & `Qwen3.5-4B`) and `NKT=7` (`BC=224`, exact 1 tile/worker for `MiniCPM5-15B`) eliminated stage imbalance completely.
   - Replaced static `nslices=2` (which split `16` tiles across `7` workers -> `50%` imbalance, `36.06 ms` worker stall on `Qwen3-1.7B` Chunk 15!) with **per-tile streaming `s_ready`** (waking workers after 1 tile) + **lock-free dynamic work-stealing** across all tiles (overlapping `stage_b(b+2)` with the tail of `sm_b(b)`). Collapsed `WRK0 wait` from **`36.06 ms → 2.52 ms`** (**97.3% HVX utilization**).
3. **`qf16` Horizontal Sum Reduction + `pack_q` L2 Prefetch** (`599860c`):
   - Replaced 10-step FP32 horizontal reduction + `Wsf_vcvt` + `vshuff` + `vsetq2` per row-pair inside `sm_b` with a 5-step `qf16` horizontal reduction packed via the existing `p_w` predicate and converted once post-loop. Standalone 8K `micro_attn` dropped an additional **`-7.9%` (`Qwen3-1.7B`) / `-9.7%` (`Qwen3.5-4B`) / `-12.5%` (`MiniCPM5-15B`)** with `min_cos=0.999999–1.000000`.

### 4.2 Long-Context Decode HMX Attention (`attention_decode_hmx.h`)
- **Persistent single `parallel_parts` + single `hmx_lock`** across all KV chunks + final `O` update on v79/v81 (eliminates ~950 futex barriers/token at 8K on `Qwen3-1.7B`).
- **Zero-stack pruned `transpose_s_tile`** for `group <= 2` (`Qwen3-1.7B`) and `group <= 4` (`Qwen3.5-4B`).

### 4.3 `Qwen3.5-4B` VTCM Hazard Fix, `PF256` Sweet Spot & Zero-Stack GDN (`gdn_conv_hvx.h`, `gdn_chunk_hmx.h`)
- **VTCM Overlap Root-Cause Fix (`f922db9`)**: Binary search isolated `PF512` `fin=False` to exact token `n=225` (`n=224` finite `max=0.434`, `n=225` exploding): `gdn_conv_dma_cb` extended past `5,767,168 B` and overwrote `input_norm → in_proj_z`'s VTCM `act_handoff` buffer. Dropping `g_act_handoff` whenever `vtcm_end > g_act_handoff.offset` + `Q6_vgather` release load restored `0 NaN/Inf` (`cos=0.999918 MATCH`).
- **`PF256` VTCM Sweet Spot (`+13.1%` over `PF512`)**: At `PF512`, `Qwen3.5-4B` `mlp_down` (`K=9216`) required `9 MB` FP16 activations -> split into `2×256` and dropped `mlp_gate_up → mlp_down` `act_handoff` (`576 MB` DDR round-trip). At `PF256`, `mlp_down` (`4.5 MB`) fits in **1 pass** with full VTCM `act_handoff` and `CB=256` `gdn_conv_dma`, lifting `pp8192` from `1,152.1 → 1,302.7 tok/s`.
- **Zero-Stack 8-Register `transpose32` & Direct-to-VTCM `load_state`** (`gdn_chunk_hmx.h`).

### 4.4 MatMul, Norm, RoPE & Combine Pipeline Optimizations
- **`hmx_q8_0.h` & `norm_hvx.h`**: HMX-overlapped `epilogue_res` `Q6_l2fetch_AP`, parallelized `g_hmx2_part_sq` reduction inside the same `parallel_parts`, 4-K-tile row-major `hmx2_pack` (`mlp_down` **`-10.0%`**), and size-aware NT stores (`> 2 MB`).
- **`paged_attention_combine` & `qkv_rope_with_cache` (`hexagon/v73`)**: Added `Q6_l2fetch_AP` + NT stores to `attn_combine`'s `act_handoff` path (`-22.2%`); added linear-stride zero-table-read fast path (eliminating 7.1 MB static index table reads), 8-row batched `l2fetch`, NT stores, and zero-division incremental RoPE counter.

### 4.5 Architectural Findings & Hardware Trade-Offs
- **On-the-Fly `Q4_K → INT8 W8A8` vs `FP16 HMX` (Standalone Hardware Benchmark)**: Measured on Hexagon v81 (`M=512`, shapes `6144×2048`, `2048×6144`, `2560×9216`): `FP16 HMX` runs at `1.27 / 1.53 / 2.61 ms` (`cos=1.000000`), while on-the-fly `Q4_K → W8A8` runs at `2.90 / 3.19 / 6.86 ms` (**2.3×–2.6× slower** due to HVX activation quantization + superblock weight rescaling + multi-group epilogue). Closing the remaining MatMul gap vs `llama.cpp` HTP0 on dense models (`Qwen3-1.7B`, `Qwen3.5-4B`) requires offline-repacked native INT4/W4A8 or `Q4_K` HMX kernel support (not on-the-fly conversion).
- **`MiniCPM5-15B` `PF512` VTCM Limit**: `moe_hvx.h` (`moe_max_rows=512`, `out_rows = 4 MB`) fills 8 MB VTCM cleanly at `PF512`, which is why `MiniCPM5-15B` outperforms `llama.cpp` HTP0 by **+34.4% ~ +38.1%** across `1K / 4K / 8K`.

---

## 5. Reproduction Commands

```powershell
# 1. Compile (x64 venv with ortools)
$env:FLAGMEGA_HEXAGON_Q4K_VRMPY='0'
C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe bench\bench_longctx_v81.py compile 1.7b --chunk 512 --force
C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe bench\bench_longctx_v81.py compile 4b --chunk 256 --force
C:\Users\<you>\.test-venv-3.11-x64\Scripts\python.exe bench\bench_longctx_v81.py compile minicpm5_15b --chunk 512 --force

# 2. Benchmark 512 / 1K / 4K / 8K + tg32@0/4K/8K + Self-Consistency (ARM64 venv)
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_longctx_v81.py bench 1.7b --chunk 512
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_longctx_v81.py bench 4b --chunk 256
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe bench\bench_longctx_v81.py bench minicpm5_15b --chunk 512

# 3. Cross-Engine Verification vs Independent llama.cpp Pure CPU (1K / 4K + 16-step greedy @ 4K)
C:\Users\<you>\.test-venv-3.11\Scripts\python.exe verify\verify_longctx_cross_engine.py 1.7b:512 4b:256 minicpm5_15b:512
```
