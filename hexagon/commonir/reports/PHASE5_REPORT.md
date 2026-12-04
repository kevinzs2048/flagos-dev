# FlagTree CommonIR → Hexagon C++17 Backend — Phase 5 Report (5A Graph Fusion + 5B Generic `scf.for` & FlagMega Asset Bridge)

**Date**: 2026-12-03  
**Hardware Target**: Qualcomm QCS8550 cDSP (`Hexagon v73-noieee`, 4 HVX 128B threads + 5th-thread async HMX + 8 MB VTCM)  
**Asset Reuse Proof**: All 12 pure-ISA Layer-2 `.so` kernels exported via `FlagTreeHexagonBackend.export_flagmega_bundle()` (`manifest.json` + SHA256 + audit badges) and executed live on QCS8550 inside a single FlagMega `HexagonSession`.  
**Strict Invariants**: **0** QuRT, **0** HAP, **0** `malloc`/`free`, **0** forbidden IEEE HVX/`vcvt` on `v73-noieee`, **0** op-level microkernels, **21/21** MLIR FileCheck lit tests PASS, **4-Gen cross-compile PASS** (`v73-noieee`, `v73-ieee`, `v79`, `v81`).

---

## 1. Headline End-to-End Qwen3-4B W4A16 Gains (Phase 4 → Phase 5, Live QCS8550)

| Qwen3-4B W4A16 Workload (36 Layers, 32Q/8KV, D=128) | Phase 4 Final (14 dispatches) | **Phase 5 Fused (10 dispatches)** | Delta | Accuracy vs NumPy FP32 |
|---|---:|---:|---:|---|
| **Decode (`M=1, L=128`)** | 1.432 ms/L (19.4 tok/s) | **1.367 ms/L (`20.3 tok/s`!)** | **+4.6%** | — |
| **Decode (`M=1, L=512`)** | 1.508 ms/L (18.4 tok/s) | **1.451 ms/L (`19.1 tok/s`!)** | **+3.8%** | **`cosine_sim = 0.999931`** |
| **Decode (`M=1, L=1024`)** | 1.675 ms/L (16.6 tok/s) | **1.601 ms/L (`17.4 tok/s`!)** | **+4.8%** | — |
| **Decode (`M=1, L=2048`)** | 1.906 ms/L (14.6 tok/s) | **1.857 ms/L (`15.0 tok/s`!)** | **+2.7%** | — |
| **Prefill (`S=512`, SAME W4A16 weights!)** | 32.128 ms/L (442.7 tok/s) | **29.297 ms/L (`485.5 tok/s` / `1.055 s` TTFT!)** | **+9.7%** | Per-op verified (`max_err ≤ 4.02e-3`) |

---

## 2. Phase 5A: Compiler-Generated Fusion & Math Optimizations (Live QCS8550)

1. **Fast Base-2 Degree-4 Chebyshev `v_exp_sf_n` (`< 3.5e-6` rel err) + 2-Step Newton `v_rcp_sf_n` (`< 6.5e-6` rel err)**:
   - Replaced 7-degree Cody-Waite Horner + `magic` trick with 1-cycle `Q6_Vw_equals_Vsf` base-2 splitting (`4` Horner rounds) and 2-step residual Newton reciprocal in [`hexagon_isa_ops.h`](../third_party/hexagon/runtime/hexagon_isa_ops.h).
   - `W4A16 Hybrid-HMX Bias+SiLU 512×9728×2560`: `5.766 ms (4.422 TFLOPS)` → **`5.372 ms (4.747 TFLOPS, max_err = 2.91e-3)`**.
2. **Balanced 3-Chunk K-Tiling (`kchunk=102,102,100`) for `K > 4096`**:
   - Cuts K-chunks on Qwen3-4B `down_proj (512×2560×9728)` from 5 → 3 (40% fewer `Y` DDR RMW passes & sync barriers).
   - `W4A16 Hybrid-HMX Bias 512×2560×9728`: `19.53 ms (P4 R3) → 7.525 ms (P4 R4)` → **`5.945 ms (4.289 TFLOPS, max_err = 3.99e-3)`** (**3.29×** total speedup!).
3. **Compiler-Generated 2D Residual SSA Epilogue (`W4A16/Q8_0 + Bias + Residual`)**:
   - Extended `emitQuantEpilogue` in [`CommonIRToHexagonCPass.cpp`](../third_party/hexagon/lib/CommonIRToHexagonCPass.cpp) to bind 2D `residual` buffers directly into `HvxSsaEmitter` for **both** Decode (`vrmpy`) and Hybrid-HMX Prefill (`M >= 32`).
   - Verified via [`test_quant_w4a16_bias_residual.mlir`](../third_party/hexagon/test/test_quant_w4a16_bias_residual.mlir):
     - Prefill `o_proj + res1 (512×2560×4096)`: **`3.505 ms` (`3.064 TFLOPS`, `max_err = 2.72e-3`)**
     - Prefill `down_proj + res2 (512×2560×9728)`: **`6.218 ms` (`4.101 TFLOPS`, `max_err = 4.02e-3`)**
     - Decode `o_proj + res1 (1×2560×4096)`: **`150.38 µs` (`39.29 GB/s`)**
     - Decode `down_proj + res2 (1×2560×9728)`: **`368.73 µs` (`38.02 GB/s`)**
4. **Fused `QKV` (`2560 → 6144`) + Zero-Copy dmabuf Offset Dispatch**:
   - Decode `qkv_fused`: `243.15 µs (3 ops)` → **`199.55 µs (1 op, -43.6 µs saved)`**.
   - Prefill `qkv_fused`: `3.313 ms (3 ops)` → **`2.611 ms (1 op, -0.70 ms saved)`**.

---

## 3. Phase 5B: Generic Composable `scf.for` Tile-Loop Emitter & FlagMega Asset Bridge

### A. Topology H — Generic Composable `scf.for` Tile-Loop Lowering (Zero Hardcoded Op Template!)
- Added `emitGenericTileLoopKernel` to [`CommonIRToHexagonCPass.cpp`](../third_party/hexagon/lib/CommonIRToHexagonCPass.cpp): automatically detects any CommonIR `scf.for` loop with `iter_args` + `scf.yield`, lowers both inside-loop and post-loop arbitrary SSA graphs via `HvxSsaEmitter` (`U=4` unrolled + `U=1` tail + `l2fetch_2d` next-slice prefetch + `v_store_nt`), across 4 HVX threads.
- Verified with a brand-new custom fused loop kernel [`test_generic_scf_loop.mlir`](../third_party/hexagon/test/test_generic_scf_loop.mlir) (`Y[j] = sum_{k=0}^{K-1} (silu(X[k,j]) * W[k,j]) + B[j]`, zero op template!) live on QCS8550:
  - `K=8, C=16384`: **`58.18 µs` (`20.28 GB/s` incl. full SiLU/slice, `max_err = 1.81e-5`, `rmse = 2.09e-6`)**
  - `K=16, C=16384`: **`132.53 µs` (`16.81 GB/s`, `max_err = 2.29e-5`, `rmse = 2.97e-6`)**
  - `K=8, C=65536`: **`352.15 µs` (`13.40 GB/s`, `max_err = 1.91e-5`, `rmse = 2.09e-6`)**

### B. Formal `FlagTreeHexagonBackend` & FlagMega Reusable Asset Bundle
- Implemented [`hexagon_backend.py`](../third_party/hexagon/backend/hexagon_backend.py) providing `FlagTreeHexagonBackend` and `export_flagmega_bundle()`.
- Exported all **12 audited pure-ISA Layer-2 `.so` kernels** + `libflagtree_hexagon_rt.so` + generated C++17 + [`manifest.json`](../results/flagmega_asset_bundle/manifest.json) into [`build/flagmega_asset_bundle/`](../results/flagmega_asset_bundle/).
- Live QCS8550 Phase 5 benchmark ([`bench_qcs8550_phase5.py`](../third_party/hexagon/backend/bench_qcs8550_phase5.py)) loaded every kernel directly from `manifest.json` inside FlagMega's `HexagonSession` — proving zero-friction asset reuse between FlagTree CommonIR and FlagMega.

---

## 4. Verification Summary

- **MLIR FileCheck Lit**: **21 / 21 PASS**
- **12-Kernel FlagMega Bundle Binary Audit (`v73-noieee`)**: All 12 `.so` passed (`ieee=0`, `vcvt=0`, `forbid=[]`)
- **Phase 5 4-Gen Cross-Compile (`v73-noieee / v73-ieee / v79 / v81`)**: **8 / 8 PASS**
- **Live QCS8550 Results JSON**: [`build/phase5_qcs8550_results.json`](../results/phase5_qcs8550_results.json)
