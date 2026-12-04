# FlagMega Hexagon v81 正确性与精度四层验证报告

> **硬件平台**：Snapdragon X2 Elite (`X2E88100`) / Qualcomm Hexagon v81 (8×128B HVX + 1×HMX + 8 MB VTCM) / Windows 11 ARM64  
> **测试原则**：全部验证均与**独立第三方参考实现**对照（PyTorch FP32 Golden & `llama.cpp` 纯 CPU `dev_name="CPU", n_gpu_layers=0`），覆盖真实 GGUF 权重、非对齐尾长、L2 脏行一致性及投机回滚等价性。

---

## 0. 验证实战价值：直接捕获并修复 3 个隐蔽真 Bug

构建这两套独立验证套件的价值在实战中连续得到证明——它们定位并根治了 3 个单靠内部自测无法暴露的隐藏精度问题：

1. **`attention_decode_hmx.h` L2-Bypass 缓存一致性 Bug**（attention_decode_hmx.h）：
   - **现象**：跨引擎纯 CPU 对账发现 `Qwen3-1.7B` 在 `t=0..126` 时 `cos = 0.998+`，但恰好在 `t=127`（`kv_len=128`，切换至 `attention_decode_hmx` 的瞬间）骤降至 `cos = 0.359 → -0.527`，`128..255` 段 PPL 飙升至 `18,359`。
   - **根因**：`qkv_rope_with_cache` 刚用 HVX 缓存写把当前新 token 的 K/V 写入 L2（脏行），紧接着 `attention_decode_hmx` 用 `kv_bypass = true` 绕过 L2 直读 DDR，读到了未刷盘的 0 值。
   - **修复**：短上下文（`L <= 1024`）及长上下文最新一组 32 token（`t0 + 32 >= L`）强制 `use_bypass = false`，历史长上下文仍保持 `use_bypass = true`（零性能回退）。修复后 `Qwen3-1.7B` 256-token PPL 从 `693.07` 恢复至 **`14.2068`（vs 纯 CPU `14.1278`，`ΔPPL = 0.559%`）**。
2. **上游 `attention_prefill_hmx.h` `hvx_exp2_f16` 高次项常数错误**（attention_prefill_hmx.h）：
   - **现象**：全算子 Golden 单测发现 `SoftmaxF16` 在 `x = -0.4835` 时 `exp2_f16` 算出 `1.1777`（应为 `0.7153`），误差严格服从 `+36.0 * x^6`。
   - **根因**：上游手写的 `Vqf16` 常数 `Q6_Vh_vsplat_R(0x5082)` 实机解码为 `+36.0`（比 `ln(2)^6 / 6! = 0.000154` 大 23 万倍）。
   - **修复**：改用与 `llama.cpp` 一致的 `Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x090c), zero_v)`（零性能损耗），单算子最大绝对误差直降 **554×–619×**（`1.89e-1 → 3.13e-4`，`cos: 0.9923 → 1.000000`）。
3. **`moe_hvx.h` `FUSED Down` 动态下标 `HVX_Vector` 栈数组编译错位 Bug**（moe_hvx.h）：
   - **现象**：`MiniCPM-V-4.7-35B` 跨引擎对账显示 `pf256` 已达 `cos = 0.9995`，但 `Decode` 仅 `cos = 0.930`（`PPL = 11.05 vs CPU 6.87`）；逐算子二分定位到 `routed_experts_token` 最后 40 行的 `FUSED Down`。
   - **根因**：`hexagon-clang++ -O3` 对动态下标的 128B HVX 栈数组（`HVX_Vector out_v[16]` / `wk[16]`）生成了错误栈寻址，多专家累加（`K>1`）被静默破坏（同时拖累了 `Qwen3.6-35B` Decode）。
   - **修复**：改为直接累加到 L2 驻留的 `j.out` + `hvx_splat_sf(j.weights[k])`，并在 `udma_push` 补全 `"memory"` 屏障。修复后 4-panel UDMA Burst 实机与参考实现达到 **`cos = 1.000000, max_abs = 0.0000000`**，`MiniCPM-V-4.7-35B` Decode vs 纯 CPU 从 `cos=0.930 / KL=0.391 / PPL=11.05` 跃升至 **`cos = 0.998937 / KL = 0.00352 / Top-1 = 98.6% / PPL = 6.8474 vs CPU 6.8721 (ΔPPL = 0.359%)`**（KL 降 **111×**，零速度损耗）。

---

## 1. 第 1 层：全算子 Golden 单元测试（18/18 项全部 `cos = 1.000000` PASS）

**复现脚本**：verify_all_ops_v81.cpp / verify_all_ops_v81.py（对照独立 PyTorch FP32 / FP64 Golden Reference）

| # | 算子 / 边界测试项 | 结果 | Cosine | 误差 / 精确指标 |
|---|---|---|---|---|
| 1 | `HMX Q8_0 MatMul + Epilogue Residual + RowStats` (`256×256×256`) | **PASS** | **`1.000000`** | `max_abs=4.14e-3`, `row_sq_rel=1.76e-4` |
| 2 | `HMX Q8_0 Fused GLU` (`silu(gate@x) * (up@x)`) | **PASS** | **`1.000000`** | `max_abs=2.95e-2` |
| 3 | `AttnDecodeHMX 1.7B` (`hd=128, 16Q/8KV, L=128`, **L2-dirty 最新 token**) | **PASS** | **`1.000000`** | `max_abs=1.45e-3` |
| 4 | `AttnDecodeHMX 1.7B` (`hd=128, 16Q/8KV, L=257`, **L2-dirty 非对齐尾长**) | **PASS** | **`1.000000`** | `max_abs=8.08e-4` |
| 5 | `AttnDecodeHMX 4B` (`hd=256, 16Q/4KV, L=128`, **L2-dirty 最新 token**) | **PASS** | **`1.000000`** | `max_abs=6.42e-4` |
| 6 | `AttnDecodeHMX 4B` (`hd=256, 16Q/4KV, L=1037`, **L2-dirty 跨 1024 阈值**) | **PASS** | **`1.000000`** | `max_abs=1.05e-4` |
| 7 | `AttnDecodeHMX 35B` (`hd=256, 16Q/2KV, L=4113`, **L2-dirty `CH=1024`**) | **PASS** | **`1.000000`** | `max_abs=9.04e-6` |
| 8 | `AttnPrefillHMX 1.7B` (`hd=128, M=256`, 精确 FP32 Softmax) | **PASS** | **`1.000000`** | `max_abs=3.38e-4` |
| 9 | `AttnPrefillHMX 1.7B` (`hd=128, M=256`, `online_fp16 qf32` 修复后) | **PASS** | **`1.000000`** | `max_abs=3.41e-4` |
| 10 | `AttnPrefillHMX 4B` (`hd=256, M=256`, `online_fp16 qf32` 修复后) | **PASS** | **`1.000000`** | `max_abs=3.13e-4` |
| 11 | `GDN DeltaRule M=1` (v81 UDMA + 融合 RMSNorm & SiLU Gate) | **PASS** | **`1.0000000`** | `res_max_abs=1.19e-6` |
| 12 | `GDN ChunkRule HMX` (`M=8` core + state `S`) | **PASS** | **`1.000000`** | `core_max=3.47e-5` |
| 13–16 | `GDN SpecReplay UDMA-HVX qf32` (`accepted = 1, 2, 5, 8`) | **PASS** | **`1.0000000`** | `max_abs = 5.96e-8 ~ 1.19e-7`（1–2 ULP） |
| 17 | `MoE VTCM FP32 Router + Exact HVX Top-8 Select` (`T=32, H=2048, E=256`) | **PASS** | **`1.0000000`** | `top8_ids = 256/256 (100% 精确)` |
| 18 | `NormHVX + MathHVX(exp/rsqrt/sig) + Argmax(151,936)` | **PASS** | **EXACT** | `norm=1.43e-6`, `exp_rel=1.05e-7`, `argmax=123456` |

---

## 2. 第 2 & 3 层：跨引擎全模型对账（FlagMega Hexagon v81 vs 独立 `llama.cpp` 纯 CPU）

**复现脚本**：verify_cross_engine_v81.py（同 `.gguf` 权重、同官方 GGUF 分词 token 序列、技术散文 + Python 代码 + 数学推理多领域语料）

| 完整真实模型 | 验证模式 | 全词表 Logits Cosine | KL 散度 `KL(CPU‖v81)` | Top-1 / Top-5 一致率 | Perplexity (PPL) 对比 |
|---|---|---|---|---|---|
| **`Qwen3-1.7B-Q4_K_M`** (28L, 151,936 词表) | Decode `M=1` (256 tok) | **`0.998023`** | `0.00688` | **`96.9%`** Top-1 | **`14.2068`** vs CPU `14.1278` (**`Δ = 0.559%`**) |
| | Native Prefill `pp256` | **`0.998655`** | **`0.00147`** | **`Top-1 MATCH`** / **`100%`** Top-5 | `finite=True` |
| | Verify `M=8` (`ctx=32`) | **`0.998772`** | — | **`8/8 (100%)`** Top-1 | `finite=True` |
| **`Qwen3.5-4B-Q4_K_M`** (32L 混合, 248,320 词表) | Decode `M=1` (256 tok) | **`0.996919`** | **`0.00327`** (med `0.00120`) | **`98.4%`** / **`96.3%`** | **`6.9267`** vs CPU `6.8993` (**`Δ = 0.398%`**) |
| | Native Prefill `pp256` | **`0.999267`** | **`0.00028`** | **`Top-1 MATCH`** / **`100%`** Top-5 | vs 自家 Decode **`cos=0.999875`** |
| | Verify `M=8` (`ctx=32`) | **`0.999083`** | **`0.00164`** | **`7/8`** / **`95%`** | `finite=True` |
| **`Qwen3.6-35B-A3B-UD-Q4_K_S`** (40L MoE, 20.89 GB) | Native Prefill `pp256` | **`0.999514`** | **`0.00270`** | **`Top-1 MATCH`** / **`100%`** Top-5 | `finite=True` |
| | Verify `M=4` (`ctx=32`) | **`0.999585`** | **`0.00219`** | **`4/4 (100%)`** / **`100%`** Top-5 | `finite=True` |
| | Verify `M=8` (`ctx=32`) | **`0.999465`** | **`0.00151`** | **`7/8`** / **`98%`** Top-5 | `finite=True` |
| | Decode `M=1` (140 tok, 跨 `kv_len=128`) | **`0.980875`** (min `0.927`, 128 无跳变) | `0.0561` | **`87.9%`** / **`83.1%`** | `7.3168` vs CPU `6.6248` |
| **`MiniCPM-V-4_7-35B-A3B-Q4_K_M`** (40L MoE, 21.16 GB, 248,144 词表) | Decode `M=1` (140 tok, 跨 `kv_len=128`) | **`0.998937`** (min `0.9947`, `t127=0.9993`) | **`0.00352`** | **`98.6%`** / **`95.9%`** | **`6.8474`** vs CPU `6.8721` (**`Δ = 0.359%`**) |
| | Native Prefill `pp256` (`2×128`) | **`0.999599`** | **`0.00038`** | **`Top-1 MATCH`** / **`100%`** Top-5 | vs 自家 Decode **`cos=0.999808`** |

### 端到端投机解码回滚等价性（vs 同引擎 Greedy `M=1`）
- `Qwen3-1.7B` (bench_mtp_verify_v81.py): **`48/48` 比特完全一致**（`M=4` & `M=8`）
- `Qwen3.5-4B` (bench_4b_spec_real.py): **`64/64` 比特完全一致**（`M=4` & `M=8`，单步回滚门控 `cos = 0.999992`）
- `Qwen3.6-35B-A3B` (bench_35b_spec_real.py): **`64/64` 比特完全一致**（`M=4` & `M=8`，单步回滚门控 `cos = 0.99834, top1 MATCH`）

---

## 3. 第 4 层：编译器单元测试与双架构交叉编译门禁

- **FlagMega Hexagon 单元测试**：**`26/26 passed` (`2.57s`)**
- **Hexagon v73 / v81 双架构全头文件交叉编译**（全部 17 个生产头文件）：**`v73_exit=0`、`v81_exit=0`**

---

## 4. 一键复现命令（CI 门禁）

```powershell
# 1. 一键全算子 Golden 单元测试（18 项 vs PyTorch FP32）
$env:PYTHONPATH='C:\Users\hj\fm-stub;C:\Users\hj\FlagTree\python;C:\Users\hj\fm-v81'
C:\Users\hj\.test-venv-3.11-x64\Scripts\python.exe C:\Users\hj\fm-v81\verify_all_ops_v81.py build
C:\Users\hj\.test-venv-3.11\Scripts\python.exe C:\Users\hj\fm-v81\verify_all_ops_v81.py run

# 2. 跨引擎全模型对账（FlagMega v81 vs 独立 llama.cpp 纯 CPU：Cos / KL / Top-1 / PPL）
C:\Users\hj\.test-venv-3.11\Scripts\python.exe C:\Users\hj\fm-v81\verify_cross_engine_v81.py 1.7b 4b 35b

# 3. FlagMega Hexagon 编译器与运行时单元测试（26/26）
C:\Users\hj\.test-venv-3.11\Scripts\python.exe -m pytest C:\Users\hj\FlagTree\python\test\flagmega\codegen\cpp\test_hexagon_program_library.py C:\Users\hj\FlagTree\python\test\flagmega\runtime\test_hexagon_runtime.py C:\Users\hj\FlagTree\python\test\flagmega\serving\test_hexagon_prefill_padding.py -q
```
