# FlagTree CommonIR → Qualcomm Hexagon C++17 后端：架构设计与实机性能全集

> **一句话定位**：纯 **FlagTree CommonIR（FLIR `tile.*` Dialect）→ Qualcomm Hexagon cDSP C++17** 通用编译器后端，一次编译管线原生覆盖 **`v73-noieee (QCS8550)` / `v73-ieee (QCS9075)` / `v79 (SM8750)` / `v81`** 四代架构；编译链路**零依赖独立 FlagMega 源码**，产出的纯 ISA Layer-2 `.so` 算子与 `manifest.json` 资产包可直接运行在 FlagMega `HexagonSession` / FastRPC 之上实现双向复用。
>
> **硬件实测平台**：Qualcomm QCS8550 cDSP（Hexagon `v73-noieee`，4 HVX 128B 硬件线程 + 第 5 专用异步 HMX 线程，8 MB VTCM，LPDDR5x cDSP UDMA 屋顶约 `50–54 GB/s`，FP16 HMX 屋顶 `7.23 TFLOPS`）。所有实机数据均在单个持久化 `HexagonSession` 内连续采集，并与 NumPy FP32 参考实现逐项校验精度。

---

## 目录

- [1. 核心结论与关键指标一览](#1-核心结论与关键指标一览)
- [2. 整体系统架构](#2-整体系统架构)
  - [2.1 端到端编译与双层解耦执行流水线](#21-端到端编译与双层解耦执行流水线)
  - [2.2 与独立 FlagMega 仓库的解耦边界与资产复用](#22-与独立-flagmega-仓库的解耦边界与资产复用)
  - [2.3 FLIR CommonIR 扩展（芯片中立别名 + PR #1421 结构体保留）](#23-flir-commonir-扩展芯片中立别名--pr-1421-结构体保留)
  - [2.4 FlagTree C++ MLIR 编译管线与模块化后端结构](#24-flagtree-c-mlir-编译管线与模块化后端结构)
  - [2.5 四代 Hexagon 目标参数化矩阵](#25-四代-hexagon-目标参数化矩阵)
  - [2.6 Layer 1 / Layer 2 运行时解耦与二进制强门禁](#26-layer-1--layer-2-运行时解耦与二进制强门禁)
- [3. 8 类算子 Topology 与核心微架构创新](#3-8-类算子-topology-与核心微架构创新)
  - [3.1 8 类通用 Topology 全景](#31-8-类通用-topology-全景)
  - [3.2 六大关键纯 ISA 微架构与代码生成突破](#32-六大关键纯-isa-微架构与代码生成突破)
- [4. QCS8550 cDSP 实机全量性能与精度基准](#4-qcs8550-cdsp-实机全量性能与精度基准)
  - [4.1 全算子性能与精度总览（8 类 Topology）](#41-全算子性能与精度总览8-类-topology)
  - [4.2 向量 / 规约 / VTCM 接力 / 盲测与 Python `@triton.jit` 明细](#42-向量--规约--vtcm-接力--盲测与-python-tritonjit-明细)
  - [4.3 纯 ISA FP16 HMX 矩阵算子明细（同步 vs 5T 异步）](#43-纯-isa-fp16-hmx-矩阵算子明细同步-vs-5t-异步)
  - [4.4 FlashAttention Prefill 全形状实测](#44-flashattention-prefill-全形状实测)
  - [4.5 量化矩阵算子 `Q8_0` & `W4A16` 全形状实测（同份权重支撑 Decode + Prefill）](#45-量化矩阵算子-q8_0--w4a16-全形状实测同份权重支撑-decode--prefill)
  - [4.6 GQA Decode / Fused QK-Norm+RoPE+KV / 通用 `scf.for` 实测](#46-gqa-decode--fused-qknormropekv--通用-scffor-实测)
  - [4.7 Qwen3-4B W4A16 单层与 36 层端到端实测（含逐算子耗时拆解）](#47-qwen3-4b-w4a16-单层与-36-层端到端实测含逐算子耗时拆解)
- [5. 关键微架构消融与跨轮次调优证据](#5-关键微架构消融与跨轮次调优证据)
  - [5.1 访存通路消融：UDMA L2-bypass vs L2-cached vs `l2fetch`](#51-访存通路消融udma-l2-bypass-vs-l2-cached-vs-l2fetch)
  - [5.2 标量广播数据放置消融：未缓存 VTCM vs L1D/L2 BSS](#52-标量广播数据放置消融未缓存-vtcm-vs-l1dl2-bss)
  - [5.3 展开因子与循环控制消融：`U=4` vs `U=2` + Lazy 加载 + 硬件 `loop0`](#53-展开因子与循环控制消融u4-vs-u2--lazy-加载--硬件-loop0)
  - [5.4 核心算子跨轮次优化轨迹汇总](#54-核心算子跨轮次优化轨迹汇总)
- [6. 质量门禁、12 算子二进制审计与 4 代跨代清单](#6-质量门禁12-算子二进制审计与-4-代跨代清单)
- [7. 代码仓库、复现构建与配套资料索引](#7-代码仓库复现构建与配套资料索引)

---

## 1. 核心结论与关键指标一览

| 维度 | 核心结果（QCS8550 实机 / 编译门禁实测） |
|---|---|
| **端到端 LLM 实测（Qwen3-4B W4A16, 36L, 32Q/8KV, D=128）** | **Decode**：`L=128` **`20.3 tok/s`**（`1.367 ms/L`）、`L=512` **`19.1 tok/s`**（`cos = 0.999931`）、`L=1024` **`17.4 tok/s`**（`1.601 ms/L`）、`L=2048` **`15.0 tok/s`**（`1.857 ms/L`）<br>**Prefill（同份 W4A16 权重，零重复拷贝）**：`S=512` **`485.5 tok/s`**（`29.297 ms/L`，36L TTFT **`1.055 s`**） |
| **矩阵算力峰值（0 HexKL，纯 ISA HMX）** | **FP16 HMX 屋顶线**：`1024³ MatMul+Bias` **`7.228 TFLOPS`**（`297.10 µs`）；`1024×2560²` **`6.225 TFLOPS`**<br>**W4A16 在线反量化 Hybrid-HMX**：`512×9728×2560` **`6.566 TFLOPS`**（达裸 FP16 HMX 的 **90.8%**） |
| **带宽密集算子峰值（cDSP 屋顶 ~50–54 GB/s）** | **多算子 VTCM 接力**（`RMSNorm→Residual`）：**`53.84 GB/s`**（`73.22 µs`，0 中间 DDR）<br>**量化 Decode**：`Q8_0 Bias+SiLU` **`49.43 GB/s`**（`537.12 µs`）；`W4A16 Bias+SiLU` **`46.82 GB/s`**（`301.10 µs`，0 µs epilogue 开销） |
| **Attention 算子峰值** | **FlashAttention Prefill (Causal)**：`H=8, S=1024, D=128` **`2.185 ms`**（`1.966 TFLOPS` full-eq，`max_err = 3.95e-4`）<br>**GQA Decode**：`32Q/8KV, D=128, L=1024` **`229.62 µs`**（`18.41 GB/s`，`max_err = 1.46e-5`）；`L=2048` **`452.00 µs`**（`18.63 GB/s`） |
| **通用性证明（0 硬编码模板）** | **Topology H 通用 `scf.for` + `iter_args` 循环下沉**：全新自定义融合循环 `sum_k(silu(X[k])*W[k]) + B` 实测 **`58.18 µs`**（`20.28 GB/s`，`max_err = 1.81e-5`）；盲测 `PolyCom+GaussExp` 0 改编译器实测 **`36.97 GB/s`** |
| **严格工程不变量与门禁** | **21 / 21** MLIR FileCheck Lit PASS；**12 / 12** Layer-2 `.so` 二进制审计 PASS（**`0` QuRT、`0` HAP、`0` `malloc/free`、`0` `hexkl_*`、`0` 禁用 IEEE HVX/`vcvt`**）；**20 / 20** 四代跨代编译审计 PASS（`v73-noieee / v73-ieee / v79 / v81`） |

---

## 2. 整体系统架构

### 2.1 端到端编译与双层解耦执行流水线

```mermaid
flowchart TD
    A["Python @triton.jit / TTIR / FLIR CommonIR MLIR<br/>(tile.* + PR #1421 !tile.struct)"] --> B["flagtree-hexagon-opt (官方 C++ MLIR Pass 管线)"]
    B --> B1["1. --tile-lower-structs=keep-for-c-emit=true<br/>(FLIR: 保留 struct/array 布局与 GEP 供 C 后端发射)"]
    B1 --> B2["2. --triton-to-hexagon-commonir=target=spec<br/>(自动 VTCM sub-tile、广播权重检测、Topology A–H 分类)"]
    B2 --> B3["3. --hexagon-bundle-vtcm-handoff=target=spec<br/>(跨算子 VTCM 驻留接力，消除中间 DDR 往返)"]
    B3 --> B4["4. --commonir-to-hexagon-c=target=spec<br/>(6 文件模块化纯 ISA C++17 生成器)"]
    B4 --> C["hexagon-clang++<br/>(-O3 -std=c++17 -fPIC -shared -nostdlib，不传 QuRT/HAP 头文件)"]
    C --> D{"Layer-2 二进制强门禁审计<br/>objdump: 0 IEEE/vcvt (v73-noieee)<br/>nm -u: 0 QuRT/HAP/malloc/hexkl"}
    D --> E["Layer-2 算子资产包<br/>kernels/libfthx_*.so + manifest.json (SHA256)"]
    E --> F["Layer-1 薄运行时桥 libflagtree_hexagon_rt.so (18.9 KB)<br/>独占 QuRT 4T HVX + 第 5 异步 HMX 线程 + 8 MB VTCM + UDMA"]
    F --> G["独立 FlagMega HexagonSession / FastRPC dmabuf<br/>(QCS8550 / QCS9075 / SM8750 / v81)"]
```

核心设计哲学可概括为三条铁律：
1. **严格纯生成式（Zero Op-Level Microkernels）**：编译器后端绝不维护手工算子模板库，所有算子融合（元素级、Row 规约、HMX Epilogue、量化 Epilogue、通用 `scf.for` 循环体）均由 `HvxSsaEmitter` 直接从 MLIR SSA DAG 发射到寄存器级 HVX/HMX/UDMA 原语。
2. **双层彻底解耦（Layer 1 vs Layer 2）**：OS/SDK 绑定逻辑（QuRT 线程池、HAP DCVS/VTCM/HMX 租约、dlopen 缓存）全部封装在仅 **18.9 KB** 的 Layer-1 薄桥 `libflagtree_hexagon_rt.so` 内；所有编译生成的 Layer-2 算子 `.so` 只通过稳定 C ABI vtable（`hexagon_rt_abi.h`）交互，**编译命令行不引入任何 QuRT/HAP 头文件目录**。
3. **跨代参数化单管线（Single Pipeline, 4 Generations）**：硬件差异（线程数、IEEE HVX 开关、HMX 版本、编译参数）收敛在 `HexagonTargetSpec`，同一份 CommonIR 无需修改即可生成四代最优机器码。

### 2.2 与独立 FlagMega 仓库的解耦边界与资产复用

FlagMega 已从 FlagTree 独立成仓。本后端严格保持**代码零耦合、资产可复用**：
- **编译期零侵入**：全部编译器代码仅位于 `FlagTree/third_party/hexagon/` + `FlagTree/cmake/FlagTreeOptions.cmake`（3 处后端注册）与 `flir`（芯片中立别名 + `--keep-for-c-emit`），完全不依赖 FlagMega 源码树。
- **运行期无缝对接**：`FlagTreeHexagonBackend.export_flagmega_bundle()` 导出标准化资产包：
  - `kernels/libfthx_*.so`：通过 `objdump`/`nm` 门禁的纯 ISA 算子二进制，统一入口符号 `flagtree_kernel_launch`，魔数 `0x46544858`（`"FTHX"`）。
  - `libflagtree_hexagon_rt.so`：Layer-1 运行时桥。
  - `manifest.json`：记录 schema `flagtree.hexagon.flagmega_asset_bundle.v1`、每个 `.so` 的 SHA256、目标架构、审计徽章与参数 ABI。
- **实机验证**：Phase 5 上板基准 `bench_qcs8550_phase5.py` 已在独立 FlagMega 的持久化 `HexagonSession` 内直接按 `manifest.json` 加载全部 12 个 Layer-2 `.so` 完成 Qwen3-4B 端到端实测。

### 2.3 FLIR CommonIR 扩展（芯片中立别名 + PR #1421 结构体保留）

| FLIR 改动文件 | 核心能力 | 兼容性 |
|---|---|---|
| `flir/include/mlir-ext/Dialect/CommonIR/IR/CommonIRAttrDefs.td` | 新增芯片中立内存层级与流水线别名：`SRAM`、`DMA_IN`、`DMA_OUT`、`Matrix`、`PIPE_DMA_IN`、`PIPE_DMA_OUT`、`PIPE_MATRIX`、`PIPE_VECTOR` | 100% 兼容既有 Ascend `UB / L1 / MTE2 / MTE3 / Cube` 命名 |
| `flir/include/mlir-ext/Dialect/CommonIR/Transforms/Passes.td`<br>`flir/lib/Dialect/CommonIR/Transforms/LowerStructs.cpp` | 为 `tile-lower-structs` 增加 `--keep-for-c-emit` 选项，保留 `!tile.struct`、`!tile.array`、`struct_gep`、`array_gep` 供 Hexagon C-Emitter 直接发射原生 C 结构体与多算子 VTCM 指针重定位 | 默认 `false`，不影响其他后端的 struct 拍平行为 |

### 2.4 FlagTree C++ MLIR 编译管线与模块化后端结构

后端位于 `FlagTree/third_party/hexagon/`，通过原生 CMake 选项 `-DFLAGTREE_BACKEND=hexagon` 自动开启 `FLAGTREE_COMMON_IR_ENABLED=ON`：

| 模块 | 文件路径 | 行数 / 职责 |
|---|---|---|
| **目标与 Pass 定义** | `include/hexagon/TargetSpec.h`<br>`include/hexagon/Passes.td` / `Passes.h` | 四代目标参数化（`v73-noieee / v73-ieee / v79 / v81`）；3 个正式 MLIR Pass TableGen 定义 |
| **前端降维与调度分类** | `lib/TritonToHexagonCommonIRPass.cpp` | TTIR → CommonIR；自动 VTCM sub-tiling（如 `16384→4096` 双缓冲）；无 `pid` 依赖 1D `broadcast_row` 权重自动检测；自动识别 8 类 Topology (`hexagon.schedule`) |
| **跨算子 VTCM 接力** | `lib/HexagonBundleVtcmHandoffPass.cpp` | 检测多阶段 `lifetime=loop_carried` 中间张量，分配持久 VTCM 缓冲并重定位 PR #1421 `struct_gep` 指针，消除中间 DDR 往返 |
| **公共 SSA 发射器** | `lib/HexagonEmitterCommon.h` | PR #1421 `StructRegistry`、`HvxSsaEmitter`（`SF/QF32` 自动状态机、Lazy 延迟向量加载、Per-Pass 反向切片 DCE、`U=4` 展开）、Stage 分析器 |
| **Topology A & B 发射** | `lib/EmitElemAndRow.cpp` | 1D UDMA 向量融合（含 `__builtin_expect` 冷标量尾）+ Row-Parallel 规约（VTCM 权重驻留、Softmax VTCM `exp` 物化、多算子 VTCM 接力） |
| **Topology C & D 发射** | `lib/EmitHmxAndFlash.cpp` | 纯 ISA HMX + 第 5 线程异步 `HVX ∥ HMX` + Ping-Pong B-Block + 编译器生成 `U=4` 融合 Epilogue；FlashAttention Prefill（0 中间 `S/P` DDR） |
| **Topology E, F, G 发射** | `lib/EmitQuantAndAttn.cpp` | `Q8_0`/`W4A16` 统一 Decode (`vrmpy`) + Prefill (`Hybrid-HMX`) 与编译器生成 `Bias`/`SiLU`/`2D Residual` Epilogue；GQA Decode；Fused QK-Norm+RoPE+KV |
| **Topology H 发射** | `lib/EmitGenericLoop.cpp` | 通用可组合 `scf.for` + `iter_args` + `scf.yield` 循环代码生成器（0 硬编码算子模板） |
| **Pass 主驱动与工具** | `lib/CommonIRToHexagonCPass.cpp`<br>`tools/flagtree-hexagon-opt.cpp` | Pass 入口、8 类 Topology 分发与独立命令行编译器 `flagtree-hexagon-opt` |
| **双层运行时与纯 ISA 头** | `runtime/hexagon_rt_abi.h`<br>`runtime/hexagon_isa_ops.h`<br>`runtime/flagtree_hexagon_rt.cpp` | Layer 1↔2 稳定 C ABI vtable；寄存器级 HVX/HMX/UDMA 原语（0 QuRT/HAP/op 微内核）；18.9 KB Layer-1 持久化运行时桥 |
| **Python 集成与驱动** | `backend/compiler.py`<br>`backend/hexagon_backend.py`<br>`backend/driver.py`<br>`backend/triton_jit.py` | MLIR→C++17→`.so` + `objdump`/`nm` 自动强审计；`FlagTreeHexagonBackend` + 12 算子 FlagMega 资产包导出器；`HexagonBundleDriver`；Python `@triton.jit` AST 前端 |

### 2.5 四代 Hexagon 目标参数化矩阵

| Target 名称 | 代表芯片 | `-march` | HVX 宽度 / 线程 | VTCM（可用预算） | 原生 IEEE HVX FP | 异步 HMX 线程 | 编译器关键标志 |
|---|---|---|---|---|---|---|---|
| **`v73-noieee`** | **QCS8550**（实机验证） | `v73` | 128B / 4T | 8 MB（7 MB） | **否**（仅 QFloat `Vqf32`，禁 `vcvt`/IEEE ALU） | 是（第 5 线程） | `-mv73 -mhvx -mhvx-length=128B -mhvx-qfloat -mno-hvx-ieee-fp -mhmx` |
| **`v73-ieee`** | **QCS9075** | `v73` | 128B / 4T | 8 MB（7 MB） | **是**（原生 `Vsf`） | 是（第 5 线程） | `-mv73 -mhvx -mhvx-length=128B -mhvx-qfloat -mhmx` |
| **`v79`** | **SM8750** | `v79` | 128B / 4T | 8 MB（7 MB） | **是**（原生 `Vsf`） | 是（第 5 线程） | `-mv79 -mhvx -mhvx-length=128B -mhvx-qfloat -mhmx` |
| **`v81`** | **下一代 cDSP** | `v81` | 128B / **6T** | 8 MB（7 MB） | **是**（原生 `Vsf`） | 是（专用 HMX 线程） | `-mv81 -mhvx -mhvx-length=128B -mhvx-qfloat -mhmx` |

### 2.6 Layer 1 / Layer 2 运行时解耦与二进制强门禁

- **Layer 1（`libflagtree_hexagon_rt.so`, 18.9 KB）**：独占 `QuRT`（4 HVX 持久线程池 + 第 5 专用异步 HMX 线程 + 无锁派发）、`HAP`（DCVS v3 MAX、8 MB VTCM/HMX 租约、`HAP_mmap_get/put`、`dlopen` 算子缓存）与 UDMA 引擎初始化。
- **Layer 2（`kernels/libfthx_*.so`, 6.3–32.3 KB）**：使用 `-nostdlib` 编译且不传 QuRT/HAP include 路径。每次编译结束由 `compiler.py` 强制执行两道二进制审计：
  1. `hexagon-llvm-objdump -d`：针对 `v73-noieee` 断言 **`0` 条禁用 IEEE HVX `.sf/.hf` ALU 或 `vcvt` 指令**（避免 QCS8550 实机 `SIGILL`）。
  2. `hexagon-nm -u`：断言 **`0` 个禁止外部符号**（无 `qurt_*`、`HAP_*`、`compute_resource_*`、`malloc/free`、`mlirAsyncRuntime*`、`hexkl_*`）。

---

## 3. 8 类算子 Topology 与核心微架构创新

### 3.1 8 类通用 Topology 全景

| Topology | `hexagon.schedule` | 典型算子 | 并行与存储调度机制 |
|---|---|---|---|
| **A** | `elem_1d_udma` | `SwiGLU+Bias+Res`、`GELU-tanh`、`QuickGELU+Res`、盲测 `PolyCom`、`vec_add/mul` | 4T HVX + 自动 sub-tile 双缓冲 L2-bypass UDMA + `U=4` SSA 融合 + `__builtin_expect` 冷标量尾 |
| **B** | `row_parallel_vtcm` / `vtcm_handoff` | `LayerNorm`、`Softmax`、`RMSNorm`、多算子 `RMSNorm→Residual` | 行级 4T 并行；1D `broadcast_row` 权重常驻 VTCM；Softmax VTCM `exp` 物化（0 重复 `exp`）；多阶段 VTCM 接力（0 中间 DDR）+ PR #1421 指针重定位 |
| **C** | `gemm_hmx_async` | `FP16 MatMul + Bias [+ SiLU / GELU]` | 第 5 专用异步 HMX 线程 `HVX ∥ HMX` + Ping-Pong B-Block + 16 指令 HVX `vshuff` 在线打包 + 编译器生成 `U=4` 融合 Epilogue |
| **D** | `flash_attn_prefill` | `FlashAttention Prefill`（Full / Causal） | 全 VTCM 驻留（0 中间 `S/P` DDR）+ 6 计数单调无锁环 + 5 级 `vshuff` `K→K^T` + 0-`vcvt` `P→HMX` + Base-2 Online Softmax |
| **E** | `quant_matmul` | `Q8_0` / `W4A16` + `Bias` / `Bias+SiLU` / `Bias+2D Residual` | **同一 `.so` 与同份权重自适应分发**：`M=1..16` 走 4T HVX `vrmpy` + L2-bypass UDMA；`M≥32` 走零转置在线反量化 Hybrid-HMX + 3-Chunk K-Tiling |
| **F** | `gqa_decode_attn` | `GQA FlashAttention Decode`（32Q/8KV） | 4-token `vdeal` 树规约（0 `vextract`）+ 2-Pass 直乘 `Vhf×Vhf` `P@V`（0 内循环溢出）+ `kBlk=64` 双缓冲 UDMA |
| **G** | `qknorm_rope_kv` | `QK-Norm + NeoX RoPE + KV Append` | 4 算子合 1，0 `vcvt`；Decode 低延迟路径（`4.13 µs`）+ Prefill 头外层连续写 + `l2fetch_2d` |
| **H** | `generic_scf_loop` | 任意 `scf.for` + `iter_args` + `scf.yield` 融合循环 | **零算子模板**：循环内与循环后任意 SSA 图均由 `HvxSsaEmitter` 通用下沉 + `l2fetch_2d` 预取 + `v_store_nt` |

### 3.2 六大关键纯 ISA 微架构与代码生成突破

1. **QFloat / SF 自动 SSA 状态机与高精度快速超越函数（`v73-noieee` 零 `vcvt`）**
   - `HvxSsaEmitter` 维护每个 SSA 值的精度域（`SF` vs `QF32`），消除冗余域转换。
   - **Base-2 4 阶 Chebyshev `v_exp_sf_n<4>`**（相对误差 `< 3.5e-6`）：利用 QCS8550 合法的单周期指令 `Q6_Vw_equals_Vsf`（`V6_vconv_w_sf`）替代早期 `12582912.0f` QFloat 魔数偏置，避免 QFloat 截断误差；将 7 阶 Cody-Waite Horner 降为 4 阶 Base-2 拟合。
   - **残差形式 Newton 倒数 `v_rcp_sf_n`**（`y + y*(1 - d*y)`）：2 步/3 步迭代消除 `2.0 - d*y` 在 QFloat 下的精度损失，使 `SwiGLU` 误差从 `8.77e-5` 骤降至 **`2.86e-6`**（精度提升 **30.7×**），`W4A16 Bias+SiLU` Prefill 从 `4.422` 提至 **`4.747 TFLOPS`**。
2. **发现并根治 QCS8550 未缓存 VTCM 标量 Bank 冲突（带来 3.03×–12.84× 实测加速）**
   - 在 Hexagon QCS8550 上，VTCM 对 128B HVX `vmem()` 吞吐极高，但对 32-bit 标量 `memw()`（如量化激活广播 `x_q / x_s / x_zsum`）**不经 L1D/L2 缓存**，4 线程并发标量读取同一地址导致 ~45 周期/次 bank 冲突，将 `M=4` 算力锁死在 ~27 GOPS。
   - 将仅 `2.5–40 KB` 的 `x_q / x_s / x_zsum` 迁至 L1D/L2 缓存静态 BSS 后变为 1 周期 L1D 命中，实测立竿见影跳升 **3.03×（M=1 Q8_0）至 12.84×（M=4 W4A16）**。
3. **第 5 专用硬件线程异步 `HVX ∥ HMX` 与 6 计数单调无锁环**
   - 在 Layer-1 运行时常驻第 5 专用 HMX 线程，通过单调递增无锁代际计数器（`s/p/o_ready_gen`、`s/p/o_consumed_gen`）实现 HMX 矩阵乘与 4 线程 HVX 打包/Online Softmax/融合尾处理完全重叠，较同步 HMX 稳定提速 **+17.8% 至 +25.5%**，无每头屏障重置与死锁风险。
4. **同份 W4A16/Q8_0 权重支撑 Decode + Prefill：零转置在线反量化 Hybrid-HMX + 3-Chunk K-Tiling**
   - 硬件对齐 Block-32 布局（`Q8_0`: `1.0625 B/w`；`W4A16`: `0.5625 B/w`，与 GGUF 开销一致）：Decode `M=1..16` 用 3 条 HVX 指令拆 4-bit nibble 喂给 `Q6_Vw_vrmpyacc_VwVubRb`（每 32 个 K 仅减一次 `8 * sum(x_q)`）；Prefill `M≥32` 通过每线程连续 L2-bypass UDMA `w_stage` 与 `epilogue` 重叠，**在线直接反量化成 HMX 32×32 交错块（0 `vcvt`、0 `vshuff` 转置）**，达成 **`6.566 TFLOPS`**（裸 FP16 HMX 的 **90.8%**）。
   - 针对 `K > 4096`（如 `down_proj K=9728`）采用均衡 **3-Chunk K-Tiling（`kchunk=102,102,100`）**，将 `Y` DDR 读写回写从 5 轮压缩到 3 轮，耗时从 `19.53 ms → 5.945 ms`（**3.29×**）。
5. **GQA Decode `vdeal` 4-Token 树规约 + 2-Pass 零溢出 `Vhf×Vhf` `P@V`**
   - 经 4-way SMT 周期预算剖析发现原 `v_hsum4_qf32`（52 指令 + 4 `vextract`/token）占总耗时 85%；改用 4-token `vdeal` 树规约（`v_hsum4_pack8_qf32` + `v_hsum16_finish_sf`，**6.75 指令/token、0 `vextract`、0 标量 `sfmpy`**），配合 2-Pass 直乘 `Q6_Wqf32_vmpy_VhfVhf(V, prob_f16)` 将栈溢出 `vmem(r29)` 从 `62 → 13`，使 `L=1024/2048` 提速 **3.60×–3.64×**。
6. **通用可组合 `scf.for` + `iter_args` 循环代码生成（Topology H）**
   - 直接解析任意 CommonIR `scf.for` 规约/累积循环与后置融合 SSA 图，自动生成 4T HVX `U=4` 主循环 + `U=1` 尾循环 + `l2fetch_2d` 下一片预取 + `v_store_nt` 非临时写回，无需新增任何算子模板。

---

## 4. QCS8550 cDSP 实机全量性能与精度基准

### 4.1 全算子性能与精度总览（8 类 Topology）

| Topology | 算子（Layer-2 `.so`） | 典型形状 | 实测耗时 | 吞吐 / 带宽 | 精度（vs FP32 参考） | 核心机制 |
|---|---|---|---:|---:|---|---|
| **A (1D UDMA)** | `SwiGLU+Bias+Res` (`@triton.jit`) | `N = 524,288` | **247.68 µs** | **42.34 GB/s** | `max_err = 2.86e-6` | 自动 sub-tile `16384→4096`，较标量 **229.0×** |
| **A (1D UDMA)** | `GELU-tanh` (`@triton.jit`) | `N = 500,003`（质数） | **273.90 µs** | 14.60 GB/s | `max_err = 1.19e-6` | 纯生成式 `v_tanh_sf_n<4>` + 冷标量尾 |
| **A (1D UDMA)** | `PolyCom+GaussExp`（盲测） | `N = 500,003`（质数） | **162.28 µs** | **36.97 GB/s** | `max_err = 8.34e-7` | 0 改编译器盲测新融合算子 |
| **A (1D UDMA)** | `QuickGELU+Res`（真 Python AST） | `N = 524,288` | **236.06 µs** | **26.65 GB/s** | `max_err = 1.67e-6` | `@triton.jit` → TTIR → C++ Pass → `.so` |
| **B (Row+VTCM)** | `LayerNorm` | `128 × 2560` | **62.10 µs** | **42.54 GB/s** | `max_err = 1.19e-6` | 自动检测 1D `broadcast_row` 权重常驻 VTCM |
| **B (Row+VTCM)** | `Softmax` | `128 × 2560` | **112.90 µs** | **23.22 GB/s** | `max_err = 1.16e-8` | VTCM 中间 `exp` 物化（0 重复 `exp`） |
| **B (VTCM Handoff)** | `Bundled RMSNorm → Residual` | `128 × 2560` | **73.22 µs** | **53.84 GB/s** | `max_err = 9.54e-7` | 2 算子 VTCM 接力（0 中间 DDR）+ PR #1421 重定位 |
| **C (Async HMX)** | `FP16 MatMul + Bias`（屋顶线） | `1024 × 1024 × 1024` | **297.10 µs** | **7.228 TFLOPS** | `rel_err = 3.78e-4` | 5th-Thread 异步 `HVX ∥ HMX` + Ping-Pong B |
| **C (Async HMX)** | `FP16 MatMul + Bias + SiLU` | `1024 × 2560 × 2560` | **3.375 ms** | **3.977 TFLOPS** | `rel_err = 2.80e-4` | 在线 HVX `vshuff` 打包 + 编译器生成 `U=4` 尾处理 |
| **D (FlashAttn)** | `FlashAttention Prefill (Causal)` | `H=8, S=1024, D=128` | **2.185 ms** | **1.966 TFLOPS** (eq) | `max_err = 3.95e-4` | `QK^T→Mask+OnlineSoftmax→PV`，0 中间 `S/P` DDR |
| **D (FlashAttn)** | `FlashAttention Prefill (Full)` | `H=8, S=1024, D=128` | **3.353 ms** | **1.281 TFLOPS** | `max_err = 2.46e-5` | 6 计数无锁环 + 5 级 `vshuff` `K^T` 转置 |
| **E (Quant Decode)** | `Q8_0 MatMul + Bias + SiLU` | `1 × 9728 × 2560` | **537.12 µs** | **49.43 GB/s** | `max_err = 2.62e-6` | 4T `vrmpy` + L2-bypass UDMA，0 µs epilogue 开销 |
| **E (Quant Decode)** | `W4A16 MatMul + Bias + SiLU` | `1 × 9728 × 2560` | **301.10 µs** | **46.82 GB/s** | `max_err = 2.86e-6` | 较 `Q8_0` 提速 **1.81×**；`M=4` 达 `335.5 GOPS` |
| **E (Hybrid HMX)** | `W4A16 Hybrid-HMX + Bias`（同权重） | `512 × 9728 × 2560` | **3.884 ms** | **6.566 TFLOPS** | `max_err = 2.48e-3` | 零转置在线反量化 + UDMA `w_stage`，裸 HMX **90.8%** |
| **E (Hybrid HMX)** | `W4A16 Hybrid-HMX + Bias + SiLU` | `512 × 9728 × 2560` | **5.372 ms** | **4.747 TFLOPS** | `max_err = 2.91e-3` | Fast Base-2 4 阶 `exp` + 2 步 `rcp` |
| **E (Hybrid HMX)** | `W4A16 Hybrid-HMX + Bias + Res` | `512 × 2560 × 9728` | **6.218 ms** | **4.101 TFLOPS** | `max_err = 4.02e-3` | 均衡 3-Chunk K-Tiling + 编译器生成 2D Residual 融合 |
| **F (GQA Decode)** | `GQA FlashAttention Decode` | `32Q/8KV, D=128, L=1024`<br>`32Q/8KV, D=128, L=2048` | **229.62 µs**<br>**452.00 µs** | **18.41 GB/s**<br>**18.63 GB/s** | `max_err = 1.46e-5`<br>`max_err = 8.51e-6` | 4-token `vdeal` 树规约（0 `vextract`）+ 直乘 `Vhf×Vhf` `P@V` |
| **G (Fused RoPE)** | `QK-Norm + NeoX RoPE + KV Append` | Decode `S=1`<br>Prefill `S=512` | **4.13 µs**<br>**2.731 ms** | — | `q_err = 9.54e-7`<br>`k/v_f16 = 0.00` | 4 算子合 1，0 `vcvt`；Prefill 头外层连续写 |
| **H (Generic `scf.for`)** | `sum_k(silu(X[k])*W[k]) + B` | `K=8, C=16384` | **58.18 µs** | **20.28 GB/s** | `max_err = 1.81e-5` | **0 算子模板**，通用 `scf.for` + `iter_args` 自动下沉 |

---

### 4.2 向量 / 规约 / VTCM 接力 / 盲测与 Python `@triton.jit` 明细

| # | 算子 & 来源 | 形状 | 实测耗时 (µs) | 有效带宽 (GB/s) | 精度 (`max_err` / 尾元素误差) |
|---:|---|---|---:|---:|---|
| 1 | `@triton.jit` SwiGLU+Bias+Res | `N = 524,288` | **247.68** | **42.34** | `2.86e-6`（较标量 229.0×） |
| 2 | `@triton.jit` GELU-tanh | `N = 524,288`<br>`N = 500,003`（质数） | **291.28**<br>**273.90** | 14.40<br>14.60 | `1.19e-6` / `tail=2.38e-7`<br>`1.19e-6` / `tail=4.87e-7` |
| 3 | `@triton.jit` Softmax | `128 × 2560`<br>`127 × 513` | **112.90**<br>**46.72** | **23.22**<br>11.16 | `1.16e-8` / `last_col=1.40e-9`<br>`5.96e-8` / `last_col=1.86e-9` |
| 4 | `@triton.jit` LayerNorm | `128 × 2560`<br>`127 × 513` | **62.10**<br>**37.90** | **42.54**<br>13.86 | `1.19e-6` / `last_col=4.77e-7`<br>`9.54e-7` / `last_col=1.79e-7` |
| 5 | Bundled `RMSNorm → Residual` | `128 × 2560`<br>`127 × 513` | **73.22**<br>**36.22** | **53.84**<br>21.64 | `9.54e-7` / `last_col=4.77e-7`<br>`9.54e-7` / `rows_done=127` |
| 6 | 盲测 `PolyCom + Gaussian Exp` | `N = 500,003`（质数） | **162.28** | **36.97** | `8.34e-7` / `tail11=4.77e-7` |
| 7 | Python `@triton.jit` QuickGELU+Res | `N = 524,288` | **236.06** | **26.65** | `1.67e-6` |

---

### 4.3 纯 ISA FP16 HMX 矩阵算子明细（同步 vs 5T 异步）

| 形状 (`M × N × K`) | 算子 & 模式 | 同步基线 (µs / TFLOPS) | **第 5 线程异步 `HVX ∥ HMX` (µs / TFLOPS)** | 异步提速 | 相对误差 `rel_err` |
|---|---|---:|---:|---:|---:|
| `256 × 256 × 256` | MatMul + Bias + SiLU (prepacked-B) | 42.75 / 0.785 | **35.27 / 0.951 TFLOPS** | **+21.1%** | `4.02e-4` |
| `512 × 512 × 512` | MatMul + Bias + SiLU (prepacked-B) | 164.00 / 1.637 | **139.20 / 1.928 TFLOPS** | **+17.8%** | `3.67e-4` |
| `512 × 512 × 512` | **MatMul + Bias 屋顶线** | — | **41.40 / 6.484 TFLOPS** | — | `2.95e-4` |
| `512 × 512 × 512` | MatMul + Bias + GELU（0 改编译器） | — | **171.75 / 1.563 TFLOPS** | — | `3.53e-4` |
| `1024 × 1024 × 1024` | MatMul + Bias + SiLU (prepacked-B) | 851.70 / 2.521 | **678.60 / 3.165 TFLOPS** | **+25.5%** | `3.83e-4` |
| `1024 × 1024 × 1024` | MatMul + Bias + SiLU (online A+B) | 1007.80 / 2.131 | **816.50 / 2.630 TFLOPS** | **+23.4%** | `3.83e-4` |
| `1024 × 1024 × 1024` | **MatMul + Bias 屋顶线** | — | **297.10 / 7.228 TFLOPS** | — | `3.78e-4` |
| `1024 × 1024 × 1024` | MatMul + Bias + GELU（0 改编译器） | — | **803.60 / 2.672 TFLOPS** | — | `3.78e-4` |
| `512 × 2560 × 2560` | MatMul + Bias + SiLU (tiled online A+B) | 2431.00 / 2.761 | **2006.60 / 3.344 TFLOPS** | **+21.1%** | `2.95e-4` |
| `512 × 2560 × 2560` | **MatMul + Bias 屋顶线 (tiled online A+B)** | — | **1523.40 / 4.405 TFLOPS** | — | `2.58e-4` |
| `1024 × 2560 × 2560` | **MatMul + Bias 屋顶线 (tiled online A+B)** | — | **2156.00 / 6.225 TFLOPS** | — | `3.59e-4` |
| `1024 × 2560 × 2560` | MatMul + Bias + SiLU (tiled online A+B) | — | **3374.67 / 3.977 TFLOPS** | — | `2.80e-4` |
| `1024 × 2560 × 2560` | MatMul + Bias + GELU (tiled online A+B) | — | **3848.00 / 3.488 TFLOPS** | — | `3.68e-4` |

---

### 4.4 FlashAttention Prefill 全形状实测

| 模式 | 形状 `(H, S, D)` | 耗时 (ms) | Actual TFLOPS | Full-Eq TFLOPS | `max_err` vs FP32 | `rmse` |
|---|---:|---:|---:|---:|---:|---:|
| Full | `8 × 256 × 64` | `0.241 ms` | `0.556` | `0.556` | `4.83e-5` | `8.63e-6` |
| Causal | `8 × 256 × 64` | `0.197 ms` | `0.341` | `0.683` | `3.68e-4` | `1.89e-5` |
| Full | `8 × 512 × 64` | `0.796 ms` | `0.674` | `0.674` | `3.87e-5` | `6.49e-6` |
| Causal | `8 × 512 × 64` | `0.588 ms` | `0.457` | `0.914` | `3.42e-4` | `1.41e-5` |
| Full | `8 × 512 × 128` | `0.936 ms` | `1.147` | `1.147` | `3.97e-5` | `6.40e-6` |
| Causal | `8 × 512 × 128` | `0.715 ms` | `0.751` | `1.502` | `4.13e-4` | `1.44e-5` |
| **Full** | **`8 × 1024 × 128`** | **`3.353 ms`** | **`1.281`** | **`1.281`** | **`2.46e-5`** | **`4.44e-6`** |
| **Causal** | **`8 × 1024 × 128`** | **`2.185 ms`** | **`0.983`** | **`1.966`** | **`3.95e-4`** | **`1.07e-5`** |

---

### 4.5 量化矩阵算子 `Q8_0` & `W4A16` 全形状实测（同份权重支撑 Decode + Prefill）

#### A. Decode 与小批路径（`M = 1 / 4 / 16`，4T HVX `vrmpy` + L2-bypass UDMA）

| 量化 | 融合 Epilogue | `(M, N, K)` | 实测耗时 (µs) | DDR 带宽 | 有效算力 | `max_err` |
|---|---|---|---:|---:|---:|---:|
| `Q8_0` | `Bias` | `(1, 2560, 2560)` | `158.34 µs` | **44.17 GB/s** | 82.8 GOPS | `2.86e-6` |
| `Q8_0` | `Bias+SiLU` | `(1, 2560, 2560)` | `158.60 µs` | **44.10 GB/s** | 82.6 GOPS | `2.86e-6` |
| `Q8_0` | `Bias` / `Bias+SiLU` | `(4, 2560, 2560)` | `220.73 / 220.23 µs` | 32.0 GB/s | 238.1 GOPS | `3.93e-6` |
| `Q8_0` | `Bias` | `(16, 2560, 2560)` | `965.53 µs` | 7.56 GB/s | 217.2 GOPS | `4.77e-6` |
| `Q8_0` | `Bias` | `(1, 9728, 2560)` | `549.32 µs` | **48.33 GB/s** | 90.7 GOPS | `2.86e-6` |
| `Q8_0` | `Bias+SiLU` | `(1, 9728, 2560)` | **`537.12 µs`** | **`49.43 GB/s`** | 92.7 GOPS | `2.62e-6` |
| `Q8_0` | `Bias+SiLU` | `(4, 9728, 2560)` | `756.47 µs` | 35.29 GB/s | **263.4 GOPS** | `4.53e-6` |
| `W4A16` | `Bias` | `(1, 2560, 2560)` | **`93.16 µs`** | **39.90 GB/s** | 140.7 GOPS | `3.34e-6` |
| `W4A16` | `Bias+SiLU` | `(1, 2560, 2560)` | `99.92 µs` | 37.20 GB/s | 131.2 GOPS | `2.62e-6` |
| `W4A16` | `Bias` | `(4, 2560, 2560)` | `174.38 µs` | 21.67 GB/s | 300.7 GOPS | `4.77e-6` |
| `W4A16` | `Bias` | `(16, 2560, 2560)` | `743.70 µs` | 5.41 GB/s | 282.0 GOPS | `4.29e-6` |
| `W4A16` | `Bias` | `(1, 9728, 2560)` | `303.43 µs` | **46.46 GB/s** | 164.2 GOPS | `4.29e-6` |
| `W4A16` | `Bias+SiLU` | `(1, 9728, 2560)` | **`301.10 µs`** | **`46.82 GB/s`** | 165.4 GOPS | `2.86e-6` |
| `W4A16` | `Bias` | `(4, 9728, 2560)` | **`593.75 µs`** | 23.99 GB/s | **`335.5 GOPS`** | `4.29e-6` |
| `W4A16` | `Bias+Residual` (`o_proj`) | `(1, 2560, 4096)` | **`150.38 µs`** | **39.29 GB/s** | — | `2.54e-2` (vs FP32) |
| `W4A16` | `Bias+Residual` (`down_proj`) | `(1, 2560, 9728)` | **`368.73 µs`** | **38.02 GB/s** | — | `3.52e-2` (vs FP32) |

#### B. Prefill Hybrid-HMX 路径（`M = 512`，同份权重在线零转置反量化 → 5T 异步 HMX）

| 量化 | 融合 Epilogue | `(M, N, K)` | 实测耗时 (ms) | 有效算力 | `max_err` |
|---|---|---|---:|---:|---:|
| `W4A16` | `Bias` | `(512, 2560, 2560)` | `1.274 ms` | **5.270 TFLOPS** | — |
| `W4A16` | `Bias+SiLU` | `(512, 2560, 2560)` | `1.752 ms` | **3.831 TFLOPS** | — |
| `W4A16` | **`Bias`**（`up_proj`） | `(512, 9728, 2560)` | **`3.884 ms`** | **`6.566 TFLOPS`** | `2.48e-3` |
| `W4A16` | **`Bias+SiLU`**（`gate_proj`, Fast Base-2） | `(512, 9728, 2560)` | **`5.372 ms`** | **`4.747 TFLOPS`** | `2.91e-3` |
| `W4A16` | **`Bias`**（`down_proj`, 3-Chunk K-Tile） | `(512, 2560, 9728)` | **`5.945 ms`** | **`4.289 TFLOPS`** | `3.99e-3` |
| `W4A16` | **`Bias+Residual`**（`o_proj`） | `(512, 2560, 4096)` | **`3.505 ms`** | **`3.064 TFLOPS`** | `2.72e-3` |
| `W4A16` | **`Bias+Residual`**（`down_proj`） | `(512, 2560, 9728)` | **`6.218 ms`** | **`4.101 TFLOPS`** | `4.02e-3` |
| `Q8_0` | `Bias` | `(512, 2560, 2560)` | `1.373 ms` | **4.890 TFLOPS** | — |
| `Q8_0` | `Bias+SiLU` | `(512, 2560, 2560)` | `1.818 ms` | **3.692 TFLOPS** | — |

---

### 4.6 GQA Decode / Fused QK-Norm+RoPE+KV / 通用 `scf.for` 实测

| 算子 | 形状 / 上下文长度 | 实测耗时 | 带宽 | 精度 |
|---|---|---:|---:|---|
| **GQA Decode** (`32Q/8KV, D=128`) | `L = 128` | **35.63 µs** | 15.63 GB/s | — |
| **GQA Decode** (`32Q/8KV, D=128`) | `L = 333`（非对齐尾） | **82.32 µs** | 16.97 GB/s | — |
| **GQA Decode** (`32Q/8KV, D=128`) | `L = 512` | **119.20 µs** | 17.87 GB/s | — |
| **GQA Decode** (`32Q/8KV, D=128`) | **`L = 1024`** | **`229.62 µs`** | **`18.41 GB/s`** | `max_err = 1.46e-5` |
| **GQA Decode** (`32Q/8KV, D=128`) | **`L = 2048`** | **`452.00 µs`** | **`18.63 GB/s`** | `max_err = 8.51e-6` |
| **Fused QK-Norm + NeoX RoPE + KV** | Decode `S = 1` | **`4.13 µs`** | — | `q_err = 9.54e-7`, `k/v_f16 = 0.00` |
| **Fused QK-Norm + NeoX RoPE + KV** | Prefill `S = 512` | **`2.731 ms`** | — | 同上 |
| **通用 `scf.for`** (`sum_k(silu(X[k])*W[k])+B`) | `K=8, C=16384` | **`58.18 µs`** | **`20.28 GB/s`** | `max_err = 1.81e-5`, `rmse = 2.09e-6` |
| **通用 `scf.for`** (`sum_k(silu(X[k])*W[k])+B`) | `K=16, C=16384` | **`132.53 µs`** | `16.81 GB/s` | `max_err = 2.29e-5`, `rmse = 2.97e-6` |
| **通用 `scf.for`** (`sum_k(silu(X[k])*W[k])+B`) | `K=8, C=65536` | **`352.15 µs`** | `13.40 GB/s` | `max_err = 1.91e-5`, `rmse = 2.09e-6` |

---

### 4.7 Qwen3-4B W4A16 单层与 36 层端到端实测（含逐算子耗时拆解）

#### A. Phase 4（14 Dispatch 未图融合）vs Phase 5（10 Dispatch 融合 QKV + 2D Residual）

| 场景（Qwen3-4B W4A16, 36L, 32Q/8KV, D=128） | Phase 4（14 dispatch） | **Phase 5（10 dispatch 融合版）** | 36 层推算总耗时 | 提升 | 端到端精度 |
|---|---:|---:|---:|---:|---|
| **Decode (`L = 128`)** | 1.432 ms/L（19.4 tok/s） | **1.367 ms/L（`20.3 tok/s`）** | 49.21 ms | **+4.6%** | — |
| **Decode (`L = 512`)** | 1.508 ms/L（18.4 tok/s） | **1.451 ms/L（`19.1 tok/s`）** | 52.23 ms | **+3.8%** | **`cosine_sim = 0.999931`** |
| **Decode (`L = 1024`)** | 1.675 ms/L（16.6 tok/s） | **1.601 ms/L（`17.4 tok/s`）** | 57.63 ms | **+4.8%** | — |
| **Decode (`L = 2048`)** | 1.906 ms/L（14.6 tok/s） | **1.857 ms/L（`15.0 tok/s`）** | 66.84 ms | **+2.7%** | — |
| **Prefill (`S = 512`, 同份权重)** | 32.128 ms/L（442.7 tok/s） | **29.297 ms/L（`485.5 tok/s`）** | **1.055 s TTFT** | **+9.7%** | 单算子 `max_err ≤ 4.02e-3` |

#### B. Phase 5 融合版逐算子耗时拆解（单层 10 Dispatch，直接加载自 `manifest.json` 资产包）

| # | 算子（单层 10 Dispatch） | Layer-2 `.so` | Decode `L=128` | Decode `L=1024`（占比） | Decode `L=2048` | Prefill `S=512`（占比） |
|---:|---|---|---:|---:|---:|---:|
| 1 | `rmsnorm1` | `libfthx_rmsnorm.so` | 4.05 µs | 4.05 µs (0.3%) | 3.95 µs | 0.240 ms (0.8%) |
| 2 | `qkv_fused` (`2560→6144`) | `libfthx_quant_w4a16_bias.so` | 198.15 µs | 199.55 µs (12.5%) | 204.65 µs | 2.611 ms (8.9%) |
| 3 | `qknorm_rope_kv` | `libfthx_qknorm_rope_kv.so` | 5.25 µs | 5.25 µs (0.3%) | 5.15 µs | 2.626 ms (9.0%) |
| 4 | `gqa_decode` / `flash_attn_causal` | `libfthx_gqa_decode_attn.so` / `flash_attn_prefill.so` | 36.40 µs | **230.80 µs (14.4%)** | 452.30 µs | 2.937 ms (10.0%) |
| 5 | `o_proj + res1` (`4096→2560`) | `libfthx_quant_w4a16_bias_residual.so` | 151.95 µs | 150.95 µs (9.4%) | 158.30 µs | 3.563 ms (12.2%) |
| 6 | `rmsnorm2` | `libfthx_rmsnorm.so` | 3.75 µs | 3.75 µs (0.2%) | 3.80 µs | 0.218 ms (0.7%) |
| 7 | `gate_silu` (`2560→9728`) | `libfthx_quant_w4a16_bias_silu.so` | 301.80 µs | 308.75 µs (19.3%) | 316.80 µs | 5.438 ms (18.6%) |
| 8 | `up_proj` (`2560→9728`) | `libfthx_quant_w4a16_bias.so` | 300.20 µs | 315.55 µs (19.7%) | 320.20 µs | 3.953 ms (13.5%) |
| 9 | `swiglu_mul` | `libfthx_vec_mul.so` | 4.75 µs | 4.65 µs (0.3%) | 4.85 µs | 1.285 ms (4.4%) |
| 10 | `down_proj + res2` (`9728→2560`) | `libfthx_quant_w4a16_bias_residual.so` | 360.60 µs | 377.60 µs (23.6%) | 386.60 µs | 6.425 ms (21.9%) |
| — | **单层合计** | **10 Dispatch（零权重重复）** | **1,366.9 µs** | **1,600.9 µs (100%)** | **1,856.6 µs** | **29.297 ms (100%)** |

> **瓶颈剖析**：在 `L=1024` Decode 下，5 个 W4A16 权重流投影合计占单层 **84.5%**（实测 DDR 带宽 `38–47 GB/s`，已逼近 QCS8550 cDSP LPDDR5x 硬件物理上限），Attention 仅占 **14.4%**（`230.8 µs`），所有 Norm/RoPE/Elementwise 合计仅占 **1.1%**（`17.7 µs`）。

---

## 5. 关键微架构消融与跨轮次调优证据

### 5.1 访存通路消融：UDMA L2-bypass vs L2-cached vs `l2fetch`

测试对象：`Q8_0 M=1 2560×2560`（QCS8550 实机同板对照）：

| 访存通路策略 | 耗时 (µs) | 有效带宽 (GB/s) | 相对速度 |
|---|---:|---:|---:|
| **UDMA 80 KB L2-bypass（`src_bypass=1`）** | **`160.60 µs`** | **`43.55 GB/s`** | **2.52×（最优）** |
| UDMA 16 KB 分块 L2-bypass | `160.87 µs` | `43.48 GB/s` | 2.52× |
| UDMA 80 KB 经 L2 缓存（`src_bypass=0`） | `257.10 µs` | `27.20 GB/s` | 1.57× |
| `l2fetch` + HVX 直接加载（无 VTCM 搬运） | `404.73 µs` | `17.28 GB/s` | 1.00×（基线） |

### 5.2 标量广播数据放置消融：未缓存 VTCM vs L1D/L2 BSS

测试对象：量化激活广播缓冲 `x_q / x_s / x_zsum`（仅 2.5–40 KB）：

| 量化矩阵算子（QCS8550 实机） | 放在未缓存 VTCM（4T bank 冲突 ~45 cyc/load） | **放在 L1D/L2 缓存 BSS（1 cyc 命中）** | 实测加速比 |
|---|---:|---:|---:|
| `Q8_0 M=1 2560×2560` | 479.28 µs（14.6 GB/s） | **158.34 µs（44.17 GB/s）** | **3.03×** |
| `W4A16 M=1 2560×2560` | 549.08 µs（6.8 GB/s） | **93.16 µs（39.90 GB/s）** | **5.89×** |
| `Q8_0 M=4 9728×2560` | 6,664.0 µs（29.9 GOPS） | **756.47 µs（263.4 GOPS）** | **8.81×** |
| `W4A16 M=4 9728×2560` | 7,623.0 µs（26.1 GOPS） | **593.75 µs（335.5 GOPS）** | **12.84×** |

### 5.3 展开因子与循环控制消融：`U=4` vs `U=2` + Lazy 加载 + 硬件 `loop0`

在 Phase 2 Round 4 实测中，盲目将融合尾处理从 `U=4` 降为 `U=2` 虽然将 `HMX-SiLU` 向量寄存器栈溢出从 `47` 降至 `0`，但由于 Hexagon v73 HVX `Vqf32` 管线具有 4 周期延迟，`U=2` 引入 50% 流水气泡导致实机**反慢 30–37%**。最终实证锁定最优策略：**全链路 `U=4` + Lazy 延迟加载 + 去掉外层 `#pragma unroll` 改用硬件 `loop0`**（同时将 `.so` 体积从 `23 KB → 15 KB`）。

### 5.4 核心算子跨轮次优化轨迹汇总

| 核心算子 / 端到端指标 | 初版实测 | 中间轮次 | **最终版实测** | 总提速 / 增益 |
|---|---:|---:|---:|---:|
| `Softmax 128×2560` | 178.0 µs | 114.0 µs | **112.90 µs（23.22 GB/s）** | **1.58×** |
| `SwiGLU+Bias+Res` 精度 (`max_err`) | `8.77e-5` | `4.29e-6` | **`2.86e-6`** | 精度提升 **30.7×** |
| `FlashAttn Prefill 8×1024×128 (Causal)` | 2.736 ms | 2.241 ms | **2.185 ms（1.966 TFLOPS eq）** | **1.25×** |
| `W4A16 Hybrid-HMX Bias 512×9728×2560` | 10.460 ms (2.44 TF) | 9.394 ms (2.72 TF) | **3.884 ms（6.566 TFLOPS）** | **2.69×** |
| `W4A16 Hybrid-HMX Bias+SiLU 512×9728×2560` | 12.699 ms (2.01 TF) | 5.766 ms (4.42 TF) | **5.372 ms（4.747 TFLOPS）** | **2.36×** |
| `W4A16 Hybrid-HMX Bias 512×2560×9728` (`down`) | 19.530 ms (1.31 TF) | 7.525 ms (3.39 TF) | **5.945 ms（4.289 TFLOPS）** | **3.29×** |
| `Q8_0 Hybrid-HMX Bias 512×2560×2560` | 4.602 ms (1.46 TF) | 4.330 ms (1.55 TF) | **1.373 ms（4.890 TFLOPS）** | **3.35×** |
| `GQA Decode 32Q/8KV D=128 L=1024` | 826.33 µs (5.12 GB/s) | 497.93 µs (8.49 GB/s) | **229.62 µs（18.41 GB/s）** | **3.60×** |
| `GQA Decode 32Q/8KV D=128 L=2048` | 1,645.88 µs (5.12 GB/s) | 990.48 µs (8.50 GB/s) | **452.00 µs（18.63 GB/s）** | **3.64×** |
| `QK-Norm+RoPE+KV Prefill S=512` | 3.943 ms | 3.782 ms | **2.731 ms** | **1.44×** |
| **Qwen3-4B 36L Decode (`L=1024`)** | 12.3 tok/s | 16.6 tok/s | **`17.4 tok/s`** | **+41.5%** |
| **Qwen3-4B 36L Decode (`L=2048`)** | 9.0 tok/s | 14.6 tok/s | **`15.0 tok/s`** | **+66.7%** |
| **Qwen3-4B 36L Prefill (`S=512`)** | 323.2 tok/s | 442.7 tok/s | **`485.5 tok/s`（TTFT 1.055 s）** | **+50.2%** |

---

## 6. 质量门禁、12 算子二进制审计与 4 代跨代清单

### 6.1 五级验证门禁全部通过

| 门禁层级 | 工具与范围 | 验证结果 |
|---|---|---|
| **Level 1：MLIR FileCheck 单元测试** | `flagtree-hexagon-opt` + `FileCheck`（纯 Host，覆盖 Topology A–H） | **21 / 21 PASS** |
| **Level 2：模拟器逐位校验** | `hexagon-sim -mv73`（底层 `v_exp` / `v_rcp` / `vdeal` / 无 `vcvt` 打包 / 零转置反量化） | **全部 0 mismatch / 精度达标** |
| **Level 3：Layer-2 二进制强审计** | `hexagon-llvm-objdump -d` + `hexagon-nm -u`（全部 12 算子资产包） | **12 / 12 PASS**（`ieee=0, vcvt=0, forbid=[]`） |
| **Level 4：四代跨代交叉编译审计** | `v73-noieee` / `v73-ieee` / `v79` / `v81` × 5 代表算子 | **20 / 20 PASS** |
| **Level 5：QCS8550 实机全链路压测** | 单持久化 `HexagonSession` + NumPy FP32 精度对照（Phase 2–5） | **全量 PASS**（`cos = 0.999931`） |

### 6.2 FlagMega 可复用 12 算子资产包审计清单（`manifest.json`, `v73-noieee`）

| # | 算子名称 | Layer-2 `.so` 文件 | 体积 | `ieee`/`vcvt` | 禁止符号 | 未定义符号 (`nm -u`) | 审计状态 |
|---:|---|---|---:|---:|---|---|---|
| 1 | `rmsnorm` | `libfthx_rmsnorm.so` | 6,336 B | `0` | `[]` | `[]`（完全独立） | PASS |
| 2 | `vec_add` | `libfthx_vec_add.so` | 6,368 B | `0` | `[]` | `[]`（完全独立） | PASS |
| 3 | `vec_mul` | `libfthx_vec_mul.so` | 6,368 B | `0` | `[]` | `[]`（完全独立） | PASS |
| 4 | `qknorm_rope_kv` | `libfthx_qknorm_rope_kv.so` | 10,432 B | `0` | `[]` | `[]`（完全独立） | PASS |
| 5 | `gqa_decode_attn` | `libfthx_gqa_decode_attn.so` | 19,000 B | `0` | `[]` | `["memset"]` | PASS |
| 6 | `flash_attn_prefill` | `libfthx_flash_attn_prefill.so` | 15,304 B | `0` | `[]` | `["memset"]` | PASS |
| 7 | `quant_w4a16_bias` | `libfthx_quant_w4a16_bias.so` | 28,224 B | `0` | `[]` | `["memset"]` | PASS |
| 8 | `quant_w4a16_bias_silu` | `libfthx_quant_w4a16_bias_silu.so` | 32,320 B | `0` | `[]` | `["memset"]` | PASS |
| 9 | `quant_w4a16_bias_residual` | `libfthx_quant_w4a16_bias_residual.so` | 28,256 B | `0` | `[]` | `["memset"]` | PASS |
| 10 | `quant_q8_0_bias` | `libfthx_quant_q8_0_bias.so` | 28,224 B | `0` | `[]` | `["memset"]` | PASS |
| 11 | `quant_q8_0_bias_silu` | `libfthx_quant_q8_0_bias_silu.so` | 32,320 B | `0` | `[]` | `["memset"]` | PASS |
| 12 | `generic_silu_weighted_sum` | `libfthx_generic_silu_weighted_sum.so` | 6,400 B | `0` | `[]` | `[]`（完全独立） | PASS |

---

## 7. 代码仓库、复现构建与配套资料索引

### 一键构建与审计验证

```bash
# 1. 拉取配套分支（均在 feat/hexagon-commonir）
git clone -b feat/hexagon-commonir https://github.com/kevinzs2048/FlagTree.git
git clone -b feat/hexagon-commonir https://github.com/kevinzs2048/flir.git
ln -s "$(pwd)/flir" FlagTree/third_party/flir

# 2. 编译 Host 编译器 + 跑全量 21 个 MLIR FileCheck Lit 测试（无需 Hexagon SDK）
export LLVM_DIR=/path/to/llvm/lib/cmake/llvm
export MLIR_DIR=/path/to/llvm/lib/cmake/mlir
./FlagTree/third_party/hexagon/scripts/build_and_test.sh

# 3. 完整编译 + 12 算子 FlagMega 资产包强审计 + 20 组 4 代跨代验证（需 Hexagon Tools）
HEXAGON_TOOLS_ROOT=/path/to/HEXAGON_TOOLS/Tools \
  ./FlagTree/third_party/hexagon/scripts/build_and_test.sh --with-dsp
```

### 配套仓库与文件链接

| 内容 | GitHub 链接 |
|---|---|
| **FlagTree Hexagon 后端代码**（`feat/hexagon-commonir`） | https://github.com/kevinzs2048/FlagTree/tree/feat/hexagon-commonir/third_party/hexagon |
| **FLIR CommonIR 配套改动**（`feat/hexagon-commonir`） | https://github.com/kevinzs2048/flir/tree/feat/hexagon-commonir |
| **16 页架构集成 HTML PPT**（适合宣讲展示） | [`FlagTree-CommonIR-Hexagon-Architecture-Deck.html`](./FlagTree-CommonIR-Hexagon-Architecture-Deck.html) |
| **环境搭建与测试手册** | [`../README.md`](../README.md) |
| **QCS8550 实机原始 JSON 数据** | [`../results/`](../results/) |
