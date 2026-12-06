# FlagTree CommonIR → Qualcomm Hexagon C++17 通用算子后端

> **定位**：纯 **FlagTree CommonIR（FLIR `tile.*` Dialect）→ Qualcomm Hexagon cDSP C++17** 通用编译器后端（支持 `v73-noieee / QCS8550`、`v73-ieee / QCS9075`、`v79`、`v81` 四代架构）。  
> **与独立 FlagMega 的关系**：编译链路**零侵入、零依赖 FlagMega 源码**；产出的 Layer-2 纯 ISA `.so` 算子与 `manifest.json` 资产包可直接运行在独立 FlagMega 的 `HexagonSession` / FastRPC dmabuf 运行时之上，实现双方算子资产复用。  
> **严格工程不变量**：所有编译生成的 Layer-2 算子 `.so` 经 `hexagon-llvm-objdump` 与 `hexagon-nm -u` 强门禁审计，保证 **0 `qurt_*`、0 `HAP_*`、0 `malloc/free`、0 `hexkl_*`、0 禁用 IEEE HVX / `vcvt`（QCS8550 `v73-noieee`）、0 算子级微内核**。

> **一站式架构与性能汇总文档**：[`Markdown 版`](doc/CommonIR-Hexagon-Architecture-and-Performance.md) ｜ [`手机自适应 HTML 版`](doc/CommonIR-Hexagon-Architecture-and-Performance-Mobile.html) ｜ **16 页架构 HTML PPT**：[`FlagTree-CommonIR-Hexagon-Architecture-Deck.html`](doc/FlagTree-CommonIR-Hexagon-Architecture-Deck.html)

---

## 目录导航

- [1. 架构设计与分层解耦](#1-架构设计与分层解耦)
- [2. 算子级性能对比数据（QCS8550 cDSP 实机）](#2-算子级性能对比数据qcs8550-cdsp-实机)
- [3. 目录、代码与脚本组织结构](#3-目录代码与脚本组织结构)
- [4. 环境搭建指南](#4-环境搭建指南)
- [5. 全链路测试方法（5 级验证门禁）](#5-全链路测试方法5-级验证门禁)
- [6. 相关文档与原始数据索引](#6-相关文档与原始数据索引)

---

## 1. 架构设计与分层解耦

```text
Python @triton.jit / TTIR / FLIR CommonIR MLIR (tile.* + PR #1421 !tile.struct)
  │
  ▼  flagtree-hexagon-opt（官方 C++ MLIR Pass 管线，零依赖 FlagMega）
  ├─ --tile-lower-structs="keep-for-c-emit=true"     (FLIR：保留 struct 布局与 GEP 供 C 后端发射)
  ├─ --triton-to-hexagon-commonir="target=<spec>"    (自动 VTCM sub-tiling、权重广播识别、Topology 分类)
  ├─ --hexagon-bundle-vtcm-handoff="target=<spec>"   (跨算子 VTCM 驻留接力，0 中间 DDR)
  └─ --commonir-to-hexagon-c="target=<spec> ..."     (模块化纯 ISA C++17 生成器：8 类 Topology)
  │
  ▼  hexagon-clang++（-O3 -std=c++17 -fPIC -shared -nostdlib，不传 QuRT/HAP 头文件目录）
  ├─ 二进制强门禁审计：
  │    • hexagon-llvm-objdump -d：0 条禁用 IEEE HVX .sf/.hf ALU / vcvt 指令（v73-noieee）
  │    • hexagon-nm -u：0 qurt_* / HAP_* / malloc / free / hexkl_*
  │
  ▼  双层解耦执行（与独立 FlagMega 资产双向复用）
  ├─ Layer 1（libflagtree_hexagon_rt.so）：薄运行时桥，独占 QuRT/HAP/HMX 队列/VTCM 租约/UDMA 环
  └─ Layer 2（kernels/libfthx_*.so + manifest.json）：纯 ISA 算子二进制，可被 FlagMega 直接复用
```

---

## 2. 算子级性能对比数据（QCS8550 cDSP 实机）

所有数据均在 **Qualcomm QCS8550 cDSP（Hexagon `v73-noieee`，4 HVX 128B 线程 + 第 5 专用异步 HMX 线程，8 MB VTCM，LPDDR5x 实测 cDSP UDMA 屋顶约 `50–54 GB/s`、FP16 HMX 屋顶 `7.23 TFLOPS`）** 上，在单个持久化 `HexagonSession` 内实测获得，并与 NumPy FP32 参考实现逐项校验精度。

### 2.1 全算子性能与精度总览（8 类 Topology，QCS8550 实机）

| Topology | 算子（Layer-2 `.so`） | 典型形状 | 实测耗时 | 吞吐 / 带宽 | 精度（vs FP32 参考） | 核心机制 |
|---|---|---|---:|---:|---|---|
| **A (1D UDMA)** | `SwiGLU+Bias+Res` (`@triton.jit`) | `N = 524,288` | **247.68 µs** | **42.34 GB/s** | `max_err = 2.86e-6` | 自动 sub-tile `16384→4096`，较标量 **229.0×** |
| **A (1D UDMA)** | `GELU-tanh` (`@triton.jit`) | `N = 500,003`（质数） | **273.90 µs** | 14.60 GB/s | `max_err = 1.19e-6` | 纯生成式 `v_tanh_sf_n<4>` + 冷标量尾 |
| **A (1D UDMA)** | `PolyCom+GaussExp`（盲测） | `N = 500,003`（质数） | **162.28 µs** | **36.97 GB/s** | `max_err = 8.34e-7` | 0 改编译器盲测新融合算子 |
| **A (1D UDMA)** | `QuickGELU+Res`（真 Python AST） | `N = 524,288` | **236.06 µs** | **26.65 GB/s** | `max_err = 1.67e-6` | `@triton.jit` → TTIR → C++ Pass → `.so` |
| **B (Row + VTCM)** | `LayerNorm` | `128 × 2560` | **62.10 µs** | **42.54 GB/s** | `max_err = 1.19e-6` | 自动检测 1D `broadcast_row` 权重驻留 VTCM |
| **B (Row + VTCM)** | `Softmax` | `128 × 2560` | **112.90 µs** | **23.22 GB/s** | `max_err = 1.16e-8` | VTCM 中间 `exp` 物化（0 重复 `exp`） |
| **B (VTCM Handoff)** | `Bundled RMSNorm → Residual` | `128 × 2560` | **73.22 µs** | **53.84 GB/s** | `max_err = 9.54e-7` | 2 算子 VTCM 接力（0 中间 DDR）+ PR #1421 指针重定位 |
| **C (Async HMX)** | `FP16 MatMul + Bias`（屋顶线） | `1024 × 1024 × 1024` | **297.10 µs** | **7.228 TFLOPS** | `rel_err = 3.78e-4` | 5th-Thread 异步 `HVX ∥ HMX` + Ping-Pong B |
| **C (Async HMX)** | `FP16 MatMul + Bias + SiLU` | `1024 × 2560 × 2560` | **3.375 ms** | **3.977 TFLOPS** | `rel_err = 2.80e-4` | 在线 HVX `vshuff` 打包 + 编译器生成 `U=4` 尾处理 |
| **D (FlashAttn)** | `FlashAttention Prefill (Causal)` | `H=8, S=1024, D=128` | **2.185 ms** | **1.966 TFLOPS**（eq） | `max_err = 3.95e-4` | `QK^T→Mask+OnlineSoftmax→PV`，0 中间 `S/P` DDR |
| **D (FlashAttn)** | `FlashAttention Prefill (Full)` | `H=8, S=1024, D=128` | **3.353 ms** | **1.281 TFLOPS** | `max_err = 2.46e-5` | 6 计数无锁环 + 纯 HVX 5 级 `vshuff` `K^T` 转置 |
| **E (Quant Decode)** | `Q8_0 MatMul + Bias + SiLU` | `1 × 9728 × 2560` | **537.12 µs** | **49.43 GB/s** | `max_err = 2.62e-6` | 4T `vrmpy` + L2-bypass UDMA，0 µs epilogue 开销 |
| **E (Quant Decode)** | `W4A16 MatMul + Bias + SiLU` | `1 × 9728 × 2560` | **301.10 µs** | **46.82 GB/s** | `max_err = 2.86e-6` | 较 `Q8_0` 提速 **1.81×**；`M=4` 达 `335.5 GOPS` |
| **E (Hybrid HMX)** | `W4A16 Hybrid-HMX + Bias`（同权重） | `512 × 9728 × 2560` | **3.884 ms** | **6.566 TFLOPS** | `max_err = 2.48e-3` | 零转置在线反量化 + UDMA `w_stage`，达裸 FP16 HMX **90.8%** |
| **E (Hybrid HMX)** | `W4A16 Hybrid-HMX + Bias + SiLU` | `512 × 9728 × 2560` | **5.372 ms** | **4.747 TFLOPS** | `max_err = 2.91e-3` | Fast Base-2 4 阶 `exp` + 2 步 `rcp` |
| **E (Hybrid HMX)** | `W4A16 Hybrid-HMX + Bias + Res` | `512 × 2560 × 9728` | **6.218 ms** | **4.101 TFLOPS** | `max_err = 4.02e-3` | 均衡 3-Chunk K-Tiling + 编译器生成 2D Residual 融合 |
| **F (GQA Decode)** | `GQA FlashAttention Decode` | `32Q/8KV, D=128, L=1024`<br>`32Q/8KV, D=128, L=2048` | **229.62 µs**<br>**452.00 µs** | **18.41 GB/s**<br>**18.63 GB/s** | `max_err = 1.46e-5`<br>`max_err = 8.51e-6` | 4-token `vdeal` 树规约（0 `vextract`）+ 直乘 `Vhf×Vhf` `P@V` |
| **G (Fused RoPE)** | `QK-Norm + NeoX RoPE + KV Append` | Decode `S=1`<br>Prefill `S=512` | **4.13 µs**<br>**2.731 ms** | — | `q_err = 9.54e-7`<br>`k/v_f16 = 0.00` | 4 算子合 1，0 `vcvt`；Prefill 头外层连续写 |
| **H (Generic `scf.for`)** | `sum_k(silu(X[k])*W[k]) + B` | `K=8, C=16384` | **58.18 µs** | **20.28 GB/s** | `max_err = 1.81e-5` | **0 算子模板**，通用 `scf.for` + `iter_args` 自动下沉 |

---

### 2.2 关键算子级消融与横向对比（同板 QCS8550 对照实验）

#### A. 访存通路对比：`Q8_0 M=1 2560×2560`（UDMA L2-bypass vs L2-cached vs `l2fetch`）

| 访存策略 | 耗时 (µs) | 有效带宽 (GB/s) | 相对倍率 |
|---|---:|---:|---:|
| **UDMA 80 KB L2-bypass（`src_bypass=1`）** | **160.60 µs** | **43.55 GB/s** | **2.52×（最优）** |
| UDMA 16 KB 分块 L2-bypass | 160.87 µs | 43.48 GB/s | 2.52× |
| UDMA 80 KB 经 L2 缓存（`src_bypass=0`） | 257.10 µs | 27.20 GB/s | 1.57× |
| `l2fetch` + HVX 直接加载（无 VTCM 搬运） | 404.73 µs | 17.28 GB/s | 1.00×（基线） |

#### B. 标量广播数据放置对比：VTCM（未缓存）vs L1D/L2 缓存 BSS（`x_q / x_s / x_zsum`）

| 量化矩阵算子（QCS8550 实机） | 放在 VTCM（4T bank 冲突 ~45 cyc/load） | **放在 L1D/L2 BSS（1 cyc 命中）** | 加速比 |
|---|---:|---:|---:|
| `Q8_0 M=1 2560×2560` | 479.28 µs（14.6 GB/s） | **158.34 µs（44.17 GB/s）** | **3.03×** |
| `W4A16 M=1 2560×2560` | 549.08 µs（6.8 GB/s） | **93.16 µs（39.90 GB/s）** | **5.89×** |
| `Q8_0 M=4 9728×2560` | 6,664.0 µs（29.9 GOPS） | **756.47 µs（263.4 GOPS）** | **8.81×** |
| `W4A16 M=4 9728×2560` | 7,623.0 µs（26.1 GOPS） | **593.75 µs（335.5 GOPS）** | **12.84×** |

#### C. 同步 HMX vs 第 5 线程异步 `HVX ∥ HMX` 对比（FP16 MatMul + Bias + SiLU）

| 矩阵形状 (`M × N × K`) | 同步执行（µs / TFLOPS） | **异步 5th-Thread（µs / TFLOPS）** | 异步提速 |
|---|---:|---:|---:|
| `256 × 256 × 256` | 42.75 µs / 0.785 | **35.27 µs / 0.951** | **+21.1%** |
| `512 × 512 × 512` | 164.00 µs / 1.637 | **139.20 µs / 1.928** | **+17.8%** |
| `1024 × 1024 × 1024`（prepacked B） | 851.70 µs / 2.521 | **678.60 µs / 3.165** | **+25.5%** |
| `512 × 2560 × 2560`（online A+B） | 2,431.0 µs / 2.761 | **2,006.6 µs / 3.344** | **+21.1%** |

#### D. 同份 W4A16 权重：Decode vs Prefill 优化轨迹对比（QCS8550 实机）

| 算子 / 形状 | 初版（R1 / R3） | 中间轮次 | **最终版（Phase 5）** | 总加速 |
|---|---:|---:|---:|---:|
| `W4A16 Hybrid-HMX Bias 512×9728×2560` | 10.460 ms (2.44 TF) | 9.394 ms (2.72 TF) | **3.884 ms (6.566 TFLOPS)** | **2.69×** |
| `W4A16 Hybrid-HMX Bias+SiLU 512×9728×2560` | 12.699 ms (2.01 TF) | 5.766 ms (4.42 TF) | **5.372 ms (4.747 TFLOPS)** | **2.36×** |
| `W4A16 Hybrid-HMX Bias 512×2560×9728` (`down_proj`) | 19.530 ms (1.31 TF) | 7.525 ms (3.39 TF) | **5.945 ms (4.289 TFLOPS)** | **3.29×** |
| `Q8_0 Hybrid-HMX Bias 512×2560×2560` | 4.602 ms (1.46 TF) | 4.330 ms (1.55 TF) | **1.373 ms (4.890 TFLOPS)** | **3.35×** |
| `GQA Decode 32Q/8KV D=128 L=1024` | 826.33 µs (5.12 GB/s) | 497.93 µs (8.49 GB/s) | **229.62 µs (18.41 GB/s)** | **3.60×** |
| `GQA Decode 32Q/8KV D=128 L=2048` | 1645.88 µs (5.12 GB/s) | 990.48 µs (8.50 GB/s) | **452.00 µs (18.63 GB/s)** | **3.64×** |
| `QK-Norm+RoPE+KV Prefill S=512` | 3.943 ms | 3.782 ms | **2.731 ms** | **1.44×** |

#### E. Qwen3-4B W4A16 单层端到端对比（36 层推算，同份权重支撑 Prefill + Decode）

| 场景（Qwen3-4B, 32Q/8KV, D=128） | Phase 4（未图融合，14 dispatch） | **Phase 5（QKV + Residual 融合，10 dispatch）** | 提升 | 端到端精度 |
|---|---:|---:|---:|---|
| **Decode (`L=128`)** | 1.432 ms/L（19.4 tok/s） | **1.367 ms/L（`20.3 tok/s`）** | +4.6% | — |
| **Decode (`L=512`)** | 1.508 ms/L（18.4 tok/s） | **1.451 ms/L（`19.1 tok/s`）** | +3.8% | **`cosine_sim = 0.999931`** |
| **Decode (`L=1024`)** | 1.675 ms/L（16.6 tok/s） | **1.601 ms/L（`17.4 tok/s`）** | +4.8% | — |
| **Decode (`L=2048`)** | 1.906 ms/L（14.6 tok/s） | **1.857 ms/L（`15.0 tok/s`）** | +2.7% | — |
| **Prefill (`S=512`)** | 32.128 ms/L（442.7 tok/s） | **29.297 ms/L（`485.5 tok/s`，TTFT `1.055 s`）** | **+9.7%** | 单算子 `max_err ≤ 4.02e-3` |

*(注：在 `L=1024` Decode 下，W4A16 权重流投影占单层 84.5%，实测带宽 `39–47 GB/s`，已逼近 QCS8550 cDSP LPDDR5x 硬件带宽上限；`GQA Decode` 仅占 14.4% = `230.8 µs`。)*

---

## 3. 目录、代码与脚本组织结构

```text
hexagon/commonir/
├── README.md                                  # 本总览文档（架构、对比数据、环境、测试）
├── patches/                                   # 挂载到 FlagTree / FLIR 的最小侵入补丁
│   ├── flagtree_cmake_options.patch           # FlagTree/cmake/FlagTreeOptions.cmake（3 处注册 hexagon）
│   ├── flir_passes_td.patch                   # FLIR TileLowerStructs --keep-for-c-emit 选项定义
│   └── flir_lower_structs_keep_for_c_emit.txt # FLIR LowerStructs.cpp keepForCEmit 保护片段
├── third_party/hexagon/                       # 完整自包含 FlagTree Hexagon CommonIR 后端（可直接拷入 FlagTree/third_party/hexagon）
│   ├── CMakeLists.txt                         # 顶层 CMake 入口（include + lib + tools）
│   ├── README.md                              # 后端内置精简说明
│   ├── include/hexagon/
│   │   ├── Passes.td / Passes.h               # 3 个 MLIR Pass TableGen 定义
│   │   └── TargetSpec.h                       # 4 代目标参数（v73-noieee / v73-ieee / v79 / v81）
│   ├── lib/
│   │   ├── CMakeLists.txt
│   │   ├── TritonToHexagonCommonIRPass.cpp    # TTIR -> CommonIR 自动 sub-tile / 调度分类
│   │   ├── HexagonBundleVtcmHandoffPass.cpp   # 多算子 VTCM 驻留接力优化 Pass
│   │   ├── HexagonEmitterCommon.h             # PR #1421 StructRegistry、HVX SF/QF32 SSA 状态机、Stage 分析器
│   │   ├── EmitElemAndRow.cpp                 # Topology A (1D UDMA) & B (Row-Parallel + VTCM Handoff)
│   │   ├── EmitHmxAndFlash.cpp                # Topology C (Async HMX GEMM) & D (FlashAttention Prefill)
│   │   ├── EmitQuantAndAttn.cpp               # Topology E (W4A16/Q8_0 Decode+Hybrid-HMX), F (GQA Decode), G (QK-Norm+RoPE+KV)
│   │   ├── EmitGenericLoop.cpp                # Topology H (通用 scf.for + iter_args 循环代码生成)
│   │   └── CommonIRToHexagonCPass.cpp         # Pass 主驱动与 Topology 分发
│   ├── tools/
│   │   ├── CMakeLists.txt
│   │   └── flagtree-hexagon-opt.cpp           # 独立 MLIR 命令行编译工具
│   ├── runtime/
│   │   ├── hexagon_rt_abi.h                   # Layer 1 ↔ Layer 2 稳定 C ABI vtable
│   │   ├── hexagon_isa_ops.h                  # 纯寄存器级 HVX/HMX/UDMA ISA 原语（0 QuRT/HAP/op 微内核）
│   │   ├── flagtree_hexagon_rt.cpp            # Layer 1 运行时桥（4T HVX + 5th HMX 异步线程 + VTCM/UDMA）
│   │   └── build_rt.sh                        # 交叉编译 libflagtree_hexagon_rt.so
│   ├── backend/
│   │   ├── compiler.py                        # MLIR -> C++17 -> .so 驱动 + objdump/nm 强门禁审计
│   │   ├── hexagon_backend.py                 # FlagTreeHexagonBackend + 12 算子 FlagMega 资产包导出器
│   │   ├── driver.py                          # HexagonBundleDriver（对接 FlagMega HexagonSession）
│   │   ├── triton_jit.py                      # Python @triton.jit AST -> TTIR 前端
│   │   └── compile_python_triton_demo.py      # Python @triton.jit 端到端编译示例
│   ├── scripts/
│   │   └── build_and_test.sh                  # 一键编译 + 21 Lit + 12 算子审计导出 + 20 组 4 代跨代验证
│   ├── test/
│   │   └── test_*.mlir                        # 21 个 MLIR FileCheck 单元测试（覆盖全部 8 类 Topology）
│   └── benchmarks/
│       ├── bench_qcs8550_phase2.py            # Phase 2：向量/规约/VTCM 接力/PR#1421/FP16 HMX 异步压测
│       ├── bench_qcs8550_phase3.py            # Phase 3：FlashAttention Prefill + Q8_0/W4A16 + 访存消融
│       ├── bench_qcs8550_phase4_qwen3.py      # Phase 4：GQA Decode + RoPE + Hybrid-HMX + Qwen3-4B 单层
│       └── bench_qcs8550_phase5.py            # Phase 5：FlagMega Bundle 加载 + 图融合 Qwen3-4B + 通用 scf.for
├── results/                                   # QCS8550 实机验证原始 JSON 与 12 算子资产清单
│   ├── results_phase2_final_8550.json
│   ├── phase3_qcs8550_results.json
│   ├── phase4_qcs8550_results.json
│   ├── phase5_qcs8550_results.json
│   └── flagmega_bundle_manifest.json
├── doc/                                       # 交互式架构与集成说明 HTML PPT（16 页，Phase 1–5 完整版）
│   └── FlagTree-CommonIR-Hexagon-Architecture-Deck.html
└── reports/                                   # 各阶段详尽技术报告
    ├── PHASE2_REPORT.md
    ├── PHASE3_REPORT.md
    ├── PHASE4_REPORT.md
    └── PHASE5_REPORT.md
```

---

## 4. 环境搭建指南

### 4.1 依赖清单

| 组件 | 用途 | 推荐版本 / 说明 |
|---|---|---|
| **Host 编译机（Linux x86_64）** | 编译 `flagtree-hexagon-opt` 与交叉编译 DSP `.so` | CMake ≥ 3.20、Ninja、GCC/Clang (C++17)、Python ≥ 3.10 |
| **LLVM / MLIR（含 `FileCheck`）** | FlagTree MLIR 后端编译与 Lit 测试 | 与 FlagTree 匹配（如 `~/.triton/llvm/llvm-*/`） |
| **FlagTree + FLIR** | 主编译器源码树与 CommonIR Dialect | `flagos-ai/FlagTree` + `flagos-ai/flir`（需含 CommonIR struct 支持 PR #1421 / #80） |
| **Hexagon Tools** | 交叉编译 Layer-2 `.so`、审计及 `hexagon-sim` | 如 Hexagon Tools `19.0.02` 或 `21.0.04`（设置 `HEXAGON_TOOLS_ROOT`） |
| **Hexagon SDK** | 仅重编 Layer-1 `libflagtree_hexagon_rt.so` 时需要 | 如 Hexagon SDK `6.5.0.0`（设置 `HEXAGON_SDK_ROOT`） |
| **QCS8550 板端运行环境** | 实机运行基准测试 | AidLux/Linux ARM64 + 独立 FlagMega Python 运行时（提供 `HexagonSession` / FastRPC） + `numpy` |

### 4.2 搭建 FlagTree + FLIR 工作区

```bash
mkdir -p flagtree-hexagon-ws && cd flagtree-hexagon-ws

# 1. 拉取 FlagTree 与 FLIR（假设已包含 CommonIR struct 支持，或基于对应分支）
git clone https://github.com/flagos-ai/FlagTree.git
git clone https://github.com/flagos-ai/flir.git
ln -s "$(pwd)/flir" FlagTree/third_party/flir

# 2. 放入本仓库中的 third_party/hexagon 源码并应用最小补丁
cp -r /path/to/flagos-dev/hexagon/commonir/third_party/hexagon FlagTree/third_party/
git -C FlagTree apply /path/to/flagos-dev/hexagon/commonir/patches/flagtree_cmake_options.patch
# 确认 flir 的 TileLowerStructs 支持 --keep-for-c-emit（参考 patches/flir_passes_td.patch 与 flir_lower_structs_keep_for_c_emit.txt）
```

### 4.3 编译 Host 编译器 `flagtree-hexagon-opt`

```bash
export LLVM_DIR=/path/to/llvm/lib/cmake/llvm
export MLIR_DIR=/path/to/llvm/lib/cmake/mlir

# 方式一：一键脚本（自动完成 CMake 配置、Ninja 编译、21 个 Lit 测试）
./FlagTree/third_party/hexagon/scripts/build_and_test.sh

# 方式二：手动 CMake（原生 FLAGTREE_BACKEND=hexagon）
cmake -G Ninja -S FlagTree -B build \
  -DCMAKE_BUILD_TYPE=TritonRelBuildWithAsserts \
  -DFLAGTREE_BACKEND=hexagon \
  -DLLVM_DIR="$LLVM_DIR" \
  -DMLIR_DIR="$MLIR_DIR"
ninja -C build flagtree-hexagon-opt
```

### 4.4 配置 Hexagon 交叉编译与 Layer-1 Runtime

```bash
export HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools
export HEXAGON_SDK_ROOT=/path/to/Hexagon_SDK/6.5.0.0

# 1. 重编 Layer-1 运行时桥 libflagtree_hexagon_rt.so（仅需一次）
./FlagTree/third_party/hexagon/runtime/build_rt.sh build/hexagon_dsp

# 2. 导出并审计全部 12 算子 FlagMega 可复用资产包
python3 FlagTree/third_party/hexagon/backend/hexagon_backend.py \
  --target v73-noieee \
  --out build/flagmega_asset_bundle
```

---

## 5. 全链路测试方法（5 级验证门禁）

### Level 1：MLIR FileCheck Lit 单元测试（21 / 21，纯 Host 无需 SDK）

```bash
./FlagTree/third_party/hexagon/scripts/build_and_test.sh
# 预期输出：=== LIT SUMMARY: 21 / 21 PASSED ===
```

覆盖全部 8 类 Topology：`test_elem_1d` / `test_triton_swiglu_auto_subtile` / `test_gelu_tanh` / `test_blind_polycom` / `test_layernorm_row_parallel` / `test_softmax_row_parallel` / `test_rmsnorm` / `test_bundle_rmsnorm_residual_vtcm` / `test_gemm_hmx_pure_bias` / `test_gemm_hmx_fused_silu` / `test_gemm_hmx_fused_gelu` / `test_flash_attn_prefill` / `test_quant_q8_0_bias[_silu]` / `test_quant_w4a16_bias[_silu|_residual]` / `test_gqa_decode_attn` / `test_qknorm_rope_kv` / `test_generic_scf_loop` / `test_vec_add` / `test_vec_mul`。

### Level 2：Hexagon 模拟器逐位验证（`hexagon-sim -mv73`）

在新增底层 HVX ISA 原语（如无 `vcvt` 的 FP32↔FP16 打包、`vdeal` 树规约、Base-2 4 阶 Chebyshev `exp`、零转置 W4A16→HMX 反量化）时，先用 `hexagon-sim -mv73` 独立验证精度后再上板：

```bash
"$HEXAGON_TOOLS_ROOT/bin/hexagon-clang++" -O3 -std=c++17 \
  -mv73 -mhvx -mhvx-length=128B -mhvx-qfloat -mno-hvx-ieee-fp \
  -IFlagTree/third_party/hexagon/runtime test_isa.cpp -o /tmp/test_isa.elf
LD_LIBRARY_PATH="/path/to/compat:${LD_LIBRARY_PATH:-}" \
  "$HEXAGON_TOOLS_ROOT/bin/hexagon-sim" -mv73 /tmp/test_isa.elf
```

### Level 3 & Level 4：Layer-2 二进制强审计 + 4 代跨代编译验证（20 / 20）

```bash
HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools \
  ./FlagTree/third_party/hexagon/scripts/build_and_test.sh --with-dsp
```

该命令自动执行：
1. 编译全部 12 个 Qwen3-4B / 通用循环算子为 Layer-2 `.so`；
2. 对每个 `.so` 强制执行 `hexagon-llvm-objdump`（确认 `ieee=0`、`vcvt=0`）与 `hexagon-nm -u`（确认 `forbid=[]`，无 QuRT/HAP/malloc/HexKL）；
3. 跨 `v73-noieee`、`v73-ieee`、`v79`、`v81` 四代架构编译并审计 5 类代表算子（共 20 组）。

### Level 5：QCS8550 实机上板测试与操作规范

**板卡纪律**（重要）：
- 每次上板均使用 `flock` 串行锁避免并发抢占 cDSP；
- 整个测试套件必须在**单个持久化 `HexagonSession` 内**跑完（不要每测一个算子就新建/销毁一次进程），两次独立 DSP 进程之间间隔 ≥ 30 秒；
- `ADSP_LIBRARY_PATH` 必须使用**分号 `;`** 分隔（而非冒号 `:`）。

```bash
# 1. 将导出的资产包与测试脚本推送到 QCS8550 板端
scp -r build/flagmega_asset_bundle user@<qcs8550-ip>:/tmp/flagtree_hx_phase5_bundle
scp FlagTree/third_party/hexagon/benchmarks/bench_qcs8550_phase5.py user@<qcs8550-ip>:/tmp/flagtree_hx_phase5_bundle/

# 2. 在板端加载 FlagMega 运行时环境并运行 Phase 5 全套验证（4 Tracks）
ssh user@<qcs8550-ip> 'flock /tmp/qwen3-q35-8550.lock bash -s' <<'EOF'
set -euo pipefail
source /path/to/flagmega/run/env.sh
export ADSP_LIBRARY_PATH="/tmp/flagtree_hx_phase5_bundle/kernels;/tmp/flagtree_hx_phase5_bundle;${ADSP_LIBRARY_PATH:-}"
export FLAGTREE_BUNDLE_DIR="/tmp/flagtree_hx_phase5_bundle"
python3 /tmp/flagtree_hx_phase5_bundle/bench_qcs8550_phase5.py
EOF
```

同样可按需运行阶段基准脚本：
- `benchmarks/bench_qcs8550_phase2.py`：9 组基础向量/规约/VTCM 接力/PR #1421/FP16 异步 HMX 屋顶线
- `benchmarks/bench_qcs8550_phase3.py`：FlashAttention Prefill + Q8_0/W4A16 + 访存消融
- `benchmarks/bench_qcs8550_phase4_qwen3.py`：GQA Decode + QK-Norm/RoPE/KV + Hybrid-HMX + Qwen3-4B 14-dispatch 基线
- `benchmarks/bench_qcs8550_phase5.py`：12 算子 FlagMega 资产包加载 + Qwen3-4B 10-dispatch 融合版 + 通用 `scf.for` 实机验证

---

## 6. 相关文档与原始数据索引

- **一站式架构设计与全量性能汇总文档（单文件完整版）**：[`doc/CommonIR-Hexagon-Architecture-and-Performance.md`](doc/CommonIR-Hexagon-Architecture-and-Performance.md)
- **交互式 CommonIR ↔ Hexagon 架构与集成 HTML PPT（16 页，Phase 1–5 全量版）**：[`doc/FlagTree-CommonIR-Hexagon-Architecture-Deck.html`](doc/FlagTree-CommonIR-Hexagon-Architecture-Deck.html)
- **分阶段详细技术与调优报告**：
  - [`reports/PHASE2_REPORT.md`](reports/PHASE2_REPORT.md)（双层架构、纯生成式 HVX、PR #1421、5T 异步 HMX `7.23 TFLOPS`）
  - [`reports/PHASE3_REPORT.md`](reports/PHASE3_REPORT.md)（FlashAttention Prefill + Q8_0/W4A16 + UDMA/BSS 微架构消融）
  - [`reports/PHASE4_REPORT.md`](reports/PHASE4_REPORT.md)（GQA Decode `vdeal`-tree + QK-Norm/RoPE + Hybrid-HMX `6.57 TFLOPS` + Qwen3-4B 全层）
  - [`reports/PHASE5_REPORT.md`](reports/PHASE5_REPORT.md)（图级融合 QKV/Residual + Fast Base-2 SiLU + 通用 `scf.for` + FlagMega 资产导出）
- **QCS8550 原始实机 JSON 日志**：
  - [`results/results_phase2_final_8550.json`](results/results_phase2_final_8550.json)
  - [`results/phase3_qcs8550_results.json`](results/phase3_qcs8550_results.json)
  - [`results/phase4_qcs8550_results.json`](results/phase4_qcs8550_results.json)
  - [`results/phase5_qcs8550_results.json`](results/phase5_qcs8550_results.json)
  - [`results/flagmega_bundle_manifest.json`](results/flagmega_bundle_manifest.json)
