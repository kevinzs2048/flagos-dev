# Qwen4-35B-A3B (`Q4_K_M`, `qwen4exp`) on Qualcomm Hexagon v81 — Adaptation, Accuracy & Performance Report

- **Platform**: Qualcomm Snapdragon X2 Elite (`X2E88100`, Hexagon v81 cDSP, 8×128B HVX + 1×HMX + 8 MB VTCM), Windows 11 ARM64 (32 GB RAM, 19.914 GiB Windows MCDM dmabuf cap)
- **FlagMega**: `kevinzs2048/FlagMega` branch `hexagon-v81` @ `c559379`
- **Model**: `Qwen4-35B-A3B-Q4_K_M.gguf` (`37,308,182,816 B` / `34.74 GiB`, 56.38B total params including 13.11 GiB Q5_0 PLE table)
- **Independent Reference**: `llama.cpp` (`7258196`, latest `master` incl. `#33831` Hexagon GDN + fusion, `#33741` Hexagon FA, `#33565` `DSV4_HC_COMB`)
- **Precision Constraint**: `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` (strict zero precision loss, 0 NaN/Inf)
- **Thermal / Power State**: Windows 11 `Max Performance Overlay` (`ded574b5-45a0-4f42-8737-46345c09c238`), cold-machine start (`TZ36 = 40.9°C`, `TZ37 = 41.9°C`)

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

## 2. Key Engineering Fixes & Optimizations (`FlagMega@c559379`)

1. **Fixed `hexagon-clang++ 21.0.04` `Q6_K` scale miscompilation (`kquant_hvx.h`, `moe_hvx.h`)**: Compiler hoisted `Q6_Wsf_vcvt_Vhf` across unrolled `q6_k` loops and emitted duplicate `v0.sf = v0.qf32` on `b = 0`, zeroing `H[0:256]`. Loading/converting `d`/`dm` directly before accumulation on v79+ fixed accuracy completely and removed 2 HVX spills.
2. **Fixed `hmx_q8_0.h` ring-wrap deadlock**: `if (pending >= 0) publish(pending);` missed `pending = -1;`, causing a double-publish race on ring wrap.
3. **HVX FP32 panel-32 `dense_matmul/gemv` (`platforms/hexagon/v73/gemv.cpp.jinja`)**: Vectorized `output_hc_down` (`256×8192`) and `output_hc_up` (`8192×256`) across 8 HVX threads (`p17`: `229 ms -> 5.4 ms`, **42.4× speedup**).
4. **Small-N Q8_0 HVX fast paths (`q8_0_rows_small` in `q8_0_hvx.h` & `q8_0_hvx_rows_small` in `hmx_q8_0.h`)**: Replaced 80×/token scalar `4×8192` `hc_*_inject` dot loops for both Decode and Native Prefill `pf128`.
5. **HVX Hyper-Connections Kernel Vectorization (`elementwise` `mul/sigmoid/silu/scale`, `broadcast_to/local`, `reduce_sum/local`)**: Vectorized the 4 scalar HC bottleneck families (78.9% of `pf128` GDN layer time) across 8 HVX threads: `sigmoid` **31.3×**, `broadcast_to` **26.8×**, `reduce_sum` **10.6×**, `mul` **6.8×** → `pf128_p14` dropped `58.08 -> 12.9 ms` (**4.5×**).
6. **Generalized Mixed-Quant HMX MoE Prefill (`moe_hmx_q4k_prefill<I8Layout, Fg, Fu, Fd>` in `moe_hvx.h`)**: Extended HMX Gate+Up+Down prefill from `Q4_K/Q4_K`-only to arbitrary `(Fg, Fu, Fd)` K-quant combinations (`Q4_K/Q6_K` whole-panel 64-tile UDMA on `blk.0..9`, `Q6_K/Q8_0` 32-tile chunked UDMA on `blk.39`) → `pf128_p16` (`blk.39`) dropped `109.72 -> 13.2 ms` (**8.3× speedup**, `routed_experts/hvx` `50.28 -> 7.43 ms`) while **halving `pf256` KL divergence** (`0.0514 -> 0.0248`)!
7. **Direct & CPU/DSP-Overlapped Overflow Staging + Stateless Suffix Skip (`hexagon_backend.py`)**:
   - Replaced 16 MiB RPC-bounce `sync_range` (`~700 MB/s`) with 8-thread `_fast_memmove` (`FLAGMEGA_HEXAGON_OVERFLOW_DIRECT=1`).
   - Skipped staging/launching pure-head stateless `suffix` (`p17`, `num_hidden_layers=0`, `0.51 GiB`) on non-final prefill chunks (`flags & 1`).
   - Overlapped CPU memcpy of the first overflow part (`p15`, `0.47 GiB`) concurrently while the DSP runs the preceding chained parts (`p00..p14`).
   - Auto-enabled single-pass `-mlong-calls` + `-Wl,-Bsymbolic` for `>= 20`-program libraries in `build.py`.
8. **Dual-arch `-mv73` / `-mv81` clean**: Compiles cleanly (`exit=0`) on both `-mv73` and `-mv81`; all 29 Qwen4/Hexagon unit tests pass.

---

## 3. Verified Cross-Engine Accuracy (Full 40 Layers on Real Hexagon v81)

All checks run against independent **`llama.cpp` (`7258196`) pure CPU** (`dev_name="CPU"`), with `FLAGMEGA_HEXAGON_Q4K_VRMPY=0` and **0 NaN/Inf**:

| Check | Cosine Similarity | KL Divergence | Top-1 Agreement | Top-5 Overlap | Perplexity (PPL) |
|---|---|---|---|---|---|
| **Decode (`140 tok` crossing `kv_len=128`) vs `llama.cpp` CPU** | **`0.992217`** (`t127=0.993621`) | **`0.02180`** | **`93.6%`** | **`90.9%`** | **v81 `5.7348`** vs CPU `5.8623` (`ΔPPL = 2.175%`, v81 lower/better*) |
| **Native `pf256` (`2×128`) vs `llama.cpp` CPU** | **`0.990786`** | **`0.02478`** | **MATCH** (`15 vs 15`) | **`100%`** | — |
| **Self-Consistency `pf256` vs `dec256` (v81)** | **`0.985561`** | — | **MATCH** (`369 vs 369`) | — | — |

*\*FlagMega Hexagon v81 uses 16-bit `int16_block32` decode activations vs `llama.cpp` CPU's 8-bit `Q8_0` activations, yielding slightly lower PPL on the evaluation text. Generalizing HMX MoE prefill to all 11 mixed-quant layers also improved `pf256` cosine from `0.9844 -> 0.9908` and cut KL in half (`0.0514 -> 0.0248`).*

---

## 4. Verified End-to-End Performance on Real Hardware

### FlagMega Hexagon v81 vs `llama.cpp` (`7258196`, latest `master` w/ `#33831` GDN + `#33741` FA, same Snapdragon X2 Elite 32 GB Windows machine, Cold Start `TZ36=40.9°C`)

| Engine / Config | Offload | Decode `tg32` | Prefill `pp128` | Prefill `pp256` | Prefill `pp512` | Prefill `pp1024` | Prefill `pp2048` | Status |
|---|---|---|---|---|---|---|---|---|
| **FlagMega Hexagon v81** (`--overflow 15,16,17`, 38L pinned) | **40/40 layers (100% DSP)** | **Wall `8.61 tok/s`** (`116.1 ms`) / DSP `19.37 tok/s` | **Wall `179.4`** / **DSP `243.8 tok/s`** | **Wall `197.1`** / **DSP `244.3 tok/s`** | **Wall `201.5`** / **DSP `247.5 tok/s`** | **Wall `203.6`** / **DSP `248.8 tok/s`** | **Wall `183.4`** / **DSP `248.9 tok/s`** | **PASS (0 NaN/Inf)** |
| **FlagMega Hexagon v81** (`--overflow 14,15,16,17`, 37L pinned) | **40/40 layers (100% DSP)** | **DSP `21.01 tok/s`** (`47.59 ms`) / Wall `6.55 tok/s` | Wall `168.5` / DSP `240.0 tok/s` | Wall `184.9` / DSP `246.1 tok/s` | Wall `187.2` / DSP `248.5 tok/s` | Wall `188.0` / DSP `249.5 tok/s` | Wall `171.3` / **DSP `250.9 tok/s`** | **PASS (0 NaN/Inf)** |
| `llama.cpp` (`7258196`) `-dev HTP0 -ngl 36 -fa 1 -ot PLE=CPU` | 36/40 HTP0 + 4L CPU | **CRASH** (`ggml-cpu/ops.cpp:5547 GGML_ASSERT`) | `135.8 tok/s` | `187.3 tok/s` | — | `193.0 tok/s` | `178.8 tok/s` | **CRASH on Decode** |
| `llama.cpp` (`7258196`) `-dev HTP0 -ngl 99 -fa 1` | 40/40 HTP0 | — | — | — | — | — | — | **CRASH** (IOVA OOM) |
| `llama.cpp` (`7258196`) Pure CPU (`-dev none -ngl 0 -t 10 -fa 1`) | 0/40 (10T CPU) | `20.46 tok/s` | `78.8 tok/s` | `96.9 tok/s` | — | — | — | PASS |

- **FlagMega Wall vs `llama.cpp@7258196` HTP0**: **`+32.1%`** (`pp128`), **`+5.2%`** (`pp256`), **`+5.5%`** (`pp1024`), **`+2.6%`** (`pp2048`) — winning on **every prompt length in real end-to-end Wall clock** while running **all 40/40 layers on Hexagon** (and with working Decode!).
- **FlagMega DSP vs `llama.cpp@7258196` HTP0** (64 GB / Linux / Android zero-overflow upper bound): **`+79.5%`** (`pp128`), **`+30.4%`** (`pp256`), **`+28.9%`** (`pp1024`), **`+39.2%`** (`pp2048`)!

### Optimization Trajectory on FlagMega Hexagon v81 (`40L Qwen4-35B-A3B`)
- **Native Prefill DSP (`pp128..pp2048`)**: `16.7 tok/s` → `47.7 tok/s` → **`243.8–250.9 tok/s`** (**15.0× total speedup**, **5.26×** over initial v81 port!).
- **Native Prefill Wall (32 GB Windows MCDM)**: `~16 tok/s` → `44.7 tok/s` → **`179.4–203.6 tok/s`** (**12.7× total speedup**!).
- **Decode DSP**: `~2.86 tok/s` → `18.16 tok/s` → **`21.01 tok/s`** (`47.59 ms`, **7.35× speedup**!).
- **Decode Wall (32 GB Windows MCDM)**: `0.27 tok/s` → `6.99 tok/s` → **`8.61 tok/s`** (`116.1 ms`, **31.9× speedup**!).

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
