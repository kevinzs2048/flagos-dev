# FlagTree CommonIR → Hexagon C++17 Backend — Phase 4 Verification & Optimization Report

**Date**: 2026-12-03  
**Hardware Target**: Qualcomm QCS8550 cDSP (`Hexagon v73-noieee`, 4 HVX 128B threads + 5th-thread async HMX + 8 MB VTCM)  
**Runtime Interoperability**: Layer-2 Pure-ISA `.so` kernels run directly on FlagMega `HexagonSession` / FastRPC dmabuf transport via `libflagtree_hexagon_rt.so` (asset-reusable across FlagTree & FlagMega).  
**Strict Invariants Verified**: **0** QuRT symbols, **0** HAP symbols, **0** `malloc`/`free`, **0** forbidden IEEE HVX/`vcvt` instructions on `v73-noieee`, **0** op-level microkernels, **19/19** MLIR FileCheck lit tests PASS, **4-Gen cross-compile PASS** (`v73-noieee`, `v73-ieee`, `v79`, `v81`).

---

## 1. Executive Summary (Qwen3-4B Full Decoder Layer — Live QCS8550)

Phase 4 completes the **end-to-end Qwen3-4B W4A16 Decoder Layer (both Prefill & Decode)** compiled 100% from FlagTree CommonIR MLIR → pure-ISA Hexagon C++17 → standalone Layer-2 `.so` kernels, verified live on QCS8550 inside a single persistent `HexagonSession`:

| Qwen3-4B Workload (W4A16, 36 Layers, 32Q/8KV, D=128) | Single-Layer Latency | 36-Layer Projection | Effective Throughput | Accuracy vs NumPy FP32 |
|---|---:|---:|---:|---|
| **Decode (`M=1`, `L=128`)** | **1.432 ms** | **51.55 ms** | **19.4 tok/s** | — |
| **Decode (`M=1`, `L=512`)** | **1.508 ms** | **54.27 ms** | **18.4 tok/s** | **`cosine_sim = 0.999928`** (`rmse=5.14e-2`) |
| **Decode (`M=1`, `L=1024`)** | **1.675 ms** | **60.31 ms** | **16.6 tok/s** | — |
| **Decode (`M=1`, `L=2048`)** | **1.906 ms** | **68.62 ms** | **14.6 tok/s** | — |
| **Prefill (`S=512`, SAME W4A16 weights!)** | **32.128 ms** | **1,156.6 ms TTFT** | **442.7 tok/s** | Per-op verified (`max_err ≤ 3.32e-3`) |

### Key Architectural Breakthroughs in Phase 4
1. **Unified Decode + Prefill Quantized Kernel (Zero Weight Duplication)**:
   - The **exact same Layer-2 `.so` and exact same W4A16/Q8_0 weight buffer** auto-dispatches `M=1..16` to 4T HVX `vrmpy` + L2-bypass UDMA (46.8 GB/s) and `M ≥ 32` to **5th-thread async HMX** via **zero-transpose online HVX dequantization** (`hvx_dequant_w4a16/q8_0_to_hmx_tile_32x32`, 0 `vcvt`, 0 `vshuff`).
   - Achieves **`6.566 TFLOPS`** (`3.884 ms`) on `W4A16 512×9728×2560` — **90.8% of raw FP16 HMX (`7.228 TFLOPS`)** with online INT4→FP16 dequantization hidden behind HMX!
   - Automatic `K`-tiling (`kchunk=64` for `K > 4096`) keeps `M=512` in a single chunk on `down_proj (512×2560×9728)` so weights are DMA'd & dequantized only **1×** instead of 4× (`19.53 ms → 7.53 ms`, **2.60× faster**).
2. **CommonIR GQA FlashAttention Decode (`vdeal`-Tree + Direct `Vhf×Vhf` `P@V`)**:
   - Replaces per-token `v_hsum4_qf32` (52 insns + 4 `vextract`/token) with a 4-token **`vdeal`-tree reduction** (`v_hsum4_pack8_qf32` + `v_hsum16_finish_sf`, 6.75 insns/token, 0 `vextract`, 0 scalar `sfmpy`), direct FP16×FP16 `Q6_Wqf32_vmpy_VhfVhf(V, prob_f16)` 2-pass `P@V` (0 inner-loop spills), and `kBlk=64` double-buffered L2-bypass UDMA.
   - Speeds up `L=1024` from **`826.33 µs → 229.62 µs`** (**3.60×**) and `L=2048` from **`1645.88 µs → 452.00 µs`** (**3.64×**, **`18.63 GB/s`**, `max_err = 8.51e-6`).
3. **CommonIR Fused QK-Norm + NeoX RoPE + KV-Cache Append (0 `vcvt`)**:
   - Single fused 4T HVX kernel replacing 4 separate ops; supports both Decode (`S=1`, **`4.13 µs`**, `q_err = 9.54e-7`, `k/v_f16_err = 0.00`) and Prefill (`S=512`, head-outer contiguous write loop + `l2fetch_2d`, **`2.73 ms`**).

---

## 2. Iterative Optimization Trajectory (Round 1 → Round 4, Live QCS8550)

| Benchmark (Live QCS8550) | Round 1 | Round 2 | Round 3 | **Round 4 (Final)** | Total Gain |
|---|---:|---:|---:|---:|---:|
| GQA Decode `32Q/8KV D=128 L=128` | 107.74 µs | 66.70 µs | 67.06 µs | **35.63 µs (15.63 GB/s)** | **3.02×** |
| GQA Decode `32Q/8KV D=128 L=333` (unaligned) | 274.17 µs | 166.58 µs | 163.90 µs | **82.32 µs (16.97 GB/s)** | **3.33×** |
| GQA Decode `32Q/8KV D=128 L=512` | 415.78 µs | 251.45 µs | 244.63 µs | **119.20 µs (17.87 GB/s)** | **3.49×** |
| GQA Decode `32Q/8KV D=128 L=1024` | 826.33 µs | 497.93 µs | 481.43 µs | **229.62 µs (18.41 GB/s)** | **3.60×** |
| GQA Decode `32Q/8KV D=128 L=2048` | 1645.88 µs | 990.48 µs | 955.28 µs | **452.00 µs (18.63 GB/s)** | **3.64×** |
| QK-Norm+RoPE+KV Prefill `S=512` | 3.943 ms | 3.782 ms | 2.743 ms | **2.731 ms** (`S=1: 4.13 µs`) | **1.44×** |
| W4A16 Hybrid-HMX Bias `512×2560²` | 3.173 ms | 2.955 ms | 1.279 ms | **1.274 ms (5.270 TFLOPS)** | **2.49×** |
| W4A16 Hybrid-HMX Bias+SiLU `512×2560²` | 3.708 ms | 3.524 ms | 1.755 ms | **1.752 ms (3.831 TFLOPS)** | **2.12×** |
| W4A16 Hybrid-HMX Bias `512×9728×2560` | 10.460 ms | 9.394 ms | 3.884 ms | **3.891 ms (6.553 TFLOPS)** | **2.69×** |
| W4A16 Hybrid-HMX Bias+SiLU `512×9728×2560` | 12.699 ms | 11.538 ms | 5.783 ms | **5.766 ms (4.422 TFLOPS)** | **2.20×** |
| W4A16 Hybrid-HMX Bias `512×2560×9728` (`down_proj`) | — | — | 19.530 ms | **7.525 ms (3.389 TFLOPS)** | **2.60×** |
| Q8_0 Hybrid-HMX Bias `512×2560²` | 4.602 ms | 4.330 ms | 1.400 ms | **1.373 ms (4.890 TFLOPS)** | **3.35×** |
| Q8_0 Hybrid-HMX Bias+SiLU `512×2560²` | 5.140 ms | 4.825 ms | 1.843 ms | **1.818 ms (3.692 TFLOPS)** | **2.83×** |
| **Qwen3-4B 36L Decode (`L=1024`)** | 12.3 tok/s | 14.4 tok/s | 14.3 tok/s | **16.6 tok/s (1.675 ms/L)** | **+35.0%** |
| **Qwen3-4B 36L Decode (`L=2048`)** | 9.0 tok/s | 11.3 tok/s | 11.5 tok/s | **14.6 tok/s (1.906 ms/L)** | **+62.2%** |
| **Qwen3-4B 36L Prefill (`S=512`)** | — | — | 323.2 tok/s | **442.7 tok/s (32.13 ms/L)** | **+37.0%** |

### What Drove Each Round
- **Round 2**: 4-way parallel `v_hsum4_qf32` + 4-token unrolled `P@V` (`GQA Decode` 1.66×), 4-way pipelined `v_signed_f32x4_to_hmx2_f16` + VTCM `nb_tiles` sizing, `v_store_nt` on `qknorm_rope_kv`.
- **Round 3**: Per-thread contiguous **L2-bypass UDMA `w_stage`** overlapped with `epilogue(mt=0)` in `quant_hmx_prefill_launch` (eliminated strided DDR stalls → **`2.72 → 6.57 TFLOPS`**!), `l2fetch_2d` in A-packing, head-outer contiguous write loop in `qknorm_rope_kv` Prefill (`3.78 → 2.74 ms`), and 2-pass zero-spill `Q6_Wqf32_vmpy_VhfVhf` `P@V` (`62 → 13` `vmem(r29)`).
- **Round 4**: Diagnosed Hexagon 4-way SMT cycle budget (~350 MHz/thread) showing `Q@K^T` `v_hsum4_qf32` was 85% of GQA Decode; replaced with **4-token `vdeal`-tree reduction** (`52 → 6.75 insns/token`, `481 → 229.6 µs`!); added **`kchunk=64` K-tiling** for `K > 4096` (`down_proj 19.53 → 7.53 ms`).

---

## 3. Per-Operator Layer Breakdown (Qwen3-4B W4A16)

### Decode (`M=1`, `L=1024`: `1.675 ms/layer` → `16.6 tok/s` across 36L)
| Operator | Layer-2 `.so` | Latency (µs) | Share |
|---|---|---:|---:|
| `rmsnorm1` + `rmsnorm2` | `libfthx_rmsnorm.so` | 8.00 µs | 0.5% |
| `q_proj` (`4096×2560`) + `k_proj` + `v_proj` (`1024×2560`×2) | `libfthx_quant_w4a16_bias.so` | 243.15 µs | 14.5% |
| `qknorm_rope_kv` (Fused QK-Norm + NeoX RoPE + KV Append) | `libfthx_qknorm_rope_kv.so` | 5.30 µs | 0.3% |
| `gqa_decode_attn` (`32Q/8KV, D=128, L=1024`) | `libfthx_gqa_decode_attn.so` | 230.60 µs | 13.8% |
| `o_proj` (`2560×4096`) | `libfthx_quant_w4a16_bias.so` | 157.35 µs | 9.4% |
| `gate_silu` (`9728×2560`, Fused SiLU) + `up_proj` (`9728×2560`) | `libfthx_quant_w4a16_bias[_silu].so` | 643.25 µs | 38.4% |
| `down_proj` (`2560×9728`) | `libfthx_quant_w4a16_bias.so` | 376.20 µs | 22.5% |
| `swiglu_mul` + `res_add1` + `res_add2` | `libfthx_vec_mul.so` / `libfthx_vec_add.so` | 11.30 µs | 0.7% |
| **Total Single Layer** | **11 Pure-ISA Ops** | **1,675.15 µs** | **100.0%** |

> **Insight**: At `L=1024`, W4A16 weight-streaming projections already account for **84.8%** of Decode latency at ~43–47 GB/s (near the QCS8550 cDSP LPDDR5X ceiling), while `gqa_decode_attn` is down to **13.8%** (`230.6 µs`).

### Prefill (`S=512`: `32.128 ms/layer` → `1.157 s` 36L TTFT / `442.7 tok/s`)
| Operator | Layer-2 `.so` | Latency (ms) | Share |
|---|---|---:|---:|
| `q_proj` + `k_proj` + `v_proj` + `o_proj` (Hybrid-HMX W4A16) | `libfthx_quant_w4a16_bias.so` | 6.254 ms | 19.5% |
| `qknorm_rope_kv` (Prefill `S=512`, `write_q_f16=1`) | `libfthx_qknorm_rope_kv.so` | 2.858 ms | 8.9% |
| `flash_attn_causal` (`H=32, S=512, D=128`, HMX Online Softmax) | `libfthx_flash_attn_prefill.so` | 2.929 ms | 9.1% |
| `gate_silu` (`512×9728×2560`, Hybrid-HMX + Fused SiLU) | `libfthx_quant_w4a16_bias_silu.so` | 5.869 ms | 18.3% |
| `up_proj` (`512×9728×2560`, Hybrid-HMX, **6.55 TFLOPS**) | `libfthx_quant_w4a16_bias.so` | 3.965 ms | 12.3% |
| `down_proj` (`512×2560×9728`, Hybrid-HMX K-Tiled) | `libfthx_quant_w4a16_bias.so` | 7.871 ms | 24.5% |
| `rmsnorm1/2` + `swiglu_mul` + `res_add1/2` | `libfthx_rmsnorm/vec_mul/vec_add.so` | 2.382 ms | 7.4% |
| **Total Single Layer** | **14 Ops (Zero Weight Duplication)** | **32.128 ms** | **100.0%** |

---

## 4. Verification, Binary Audit & 4-Gen Cross-Compile

- **MLIR Lit Tests**: **19 / 19 PASS** (`test_gqa_decode_attn.mlir`, `test_qknorm_rope_kv.mlir`, `test_rmsnorm.mlir`, `test_vec_mul.mlir`, `test_vec_add.mlir`, plus all 14 Phase 1–3 tests).
- **Strict Layer-2 Binary Audit (`v73-noieee`)**:
  - `libfthx_gqa_decode_attn.so` (`18,968 B`): `ieee=0`, `forbid=[]`
  - `libfthx_qknorm_rope_kv.so` (`10,432 B`): `ieee=0`, `forbid=[]`, `undef=[]`
  - `libfthx_quant_w4a16_bias.so` (`28,192 B`): `ieee=0`, `forbid=[]`
  - `libfthx_quant_w4a16_bias_silu.so` (`32,320 B`): `ieee=0`, `forbid=[]`
  - `libfthx_quant_q8_0_bias.so` (`28,192 B`): `ieee=0`, `forbid=[]`
  - `libfthx_quant_q8_0_bias_silu.so` (`32,320 B`): `ieee=0`, `forbid=[]`
- **4-Generation Cross-Compile (`v73-noieee`, `v73-ieee`, `v79`, `v81`)**: **12 / 12 PASS** with `ieee=0` forbidden ops.
- **Raw Live JSON**: [`build/phase4_qcs8550_results.json`](../results/phase4_qcs8550_results.json)

---

## 5. Modified & Added Files

- Pure-ISA Primitives: [`hexagon_isa_ops.h`](../third_party/hexagon/runtime/hexagon_isa_ops.h)
- CommonIR → Hexagon C++17 Emitter: [`CommonIRToHexagonCPass.cpp`](../third_party/hexagon/lib/CommonIRToHexagonCPass.cpp)
- Live QCS8550 Benchmark Suite: [`bench_qcs8550_phase4_qwen3.py`](../third_party/hexagon/backend/bench_qcs8550_phase4_qwen3.py)
- MLIR FileCheck Lit Tests: [`test_gqa_decode_attn.mlir`](../third_party/hexagon/test/test_gqa_decode_attn.mlir), [`test_qknorm_rope_kv.mlir`](../third_party/hexagon/test/test_qknorm_rope_kv.mlir), [`test_rmsnorm.mlir`](../third_party/hexagon/test/test_rmsnorm.mlir), [`test_vec_mul.mlir`](../third_party/hexagon/test/test_vec_mul.mlir), [`test_vec_add.mlir`](../third_party/hexagon/test/test_vec_add.mlir)

---

## 6. Recommended Phase 5 Directions (Asset-Reusable with FlagMega)

1. **Composable Generic `scf.for` / `tile.*` Loop Emitter** (eliminate topology-specific templates further so arbitrary new Triton/CommonIR fusion patterns lower generically to HVX/HMX/UDMA).
2. **Decoder Graph-Level Fusion (Zero Extra Dispatch Overhead)**:
   - Fused `QKV` (`2560 → 6144`) & `Gate+Up` (`2560 → 19456`) W4A16 projections (cuts activation quantization & dispatch count by 2×!).
   - Fused `W4A16 + Residual Add` epilogue for `o_proj` & `down_proj` (compiler-generated 2-input SSA epilogue → saves `res_add1/2` DDR round-trips!).
   - Fast `SiLU` epilogue in Hybrid-HMX Prefill (using `v_exp2_neg_sf_n<4>` base-2 sigmoid instead of degree-7 `v_exp_sf_n` → lifts `gate_silu` from `4.42 → ~5.8+ TFLOPS`!).
3. **Formal FlagTree ↔ FlagMega Integration**: Register `FlagTreeHexagonBackend` into FlagTree's backend registry and expose a clean C/Python export ABI so emitted Layer-2 `.so` / C++17 kernels plug directly into FlagMega's runtime & operator library.
