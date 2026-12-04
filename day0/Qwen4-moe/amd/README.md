# Qwen4-35B-A3B W8A8 on AMD Ryzen AI Max+ 395 (gfx1151)

## Introduction

Qwen4-35B-A3B W8A8 (int8 per-channel weights, dynamic per-token int8 activations, BF16 PLE table) served by vLLM 0.32.0 with
vllm-plugin-FL, FlagGems and FlagGems-vllm on one Radeon 8060S (gfx1151, 40 CU, unified memory). Every model operator runs on
FlagGems / FlagGems-vllm Triton kernels compiled by FlagTree (`VLLM_FL_STRICT=1`). Released 2026-12-04 as a Harbor image built on
the FlagOS AMD base image; the three adaptation packages are replaced by the commits below.

## Release files and source code

[Harbor README](context/README.md) · [Release Dockerfile](context/Dockerfile) · [Build the image / run on the host](BUILD.md) ·
[Troubleshooting](TROUBLESHOOTING.md) · [Evaluation](EVAL.md) · [Wheel manifest](context/release.json) · [Measurements](evidence/)

The three operator and integration packages come from branch `qwen4-moe-20261204` of the **kevinzs2048 forks** (none of these
commits is in upstream). The table links to the source used to build each wheel; `context/release.json` records the tree and
wheel hashes.

| Component | Commit in the Harbor image | Where to inspect the changes |
|---|---|---|
| FlagGems | [`e94848f5`](https://github.com/kevinzs2048/FlagGems/commit/e94848f530bad30659440b40a7e2d719c52b9da6) | [W8A8 GEMM / fused-quant decode GEMV](https://github.com/kevinzs2048/FlagGems/blob/e94848f530bad30659440b40a7e2d719c52b9da6/src/flag_gems/fused/w8a8_gemm.py), [MoE W8A8 decode GEMV](https://github.com/kevinzs2048/FlagGems/blob/e94848f530bad30659440b40a7e2d719c52b9da6/src/flag_gems/fused/moe_w8a8_gemv.py), [bf16 linear: wide prefill GEMM, multi-row GEMV (lm_head, HC)](https://github.com/kevinzs2048/FlagGems/blob/e94848f530bad30659440b40a7e2d719c52b9da6/src/flag_gems/ops/linear.py) |
| FlagGems-vllm | [`bae90d83`](https://github.com/kevinzs2048/FlagGems-vllm/commit/bae90d83f12775bb26f222e2e26b325405edb35d) | [top-k routing softmax (register-resident, 2026-12-04)](https://github.com/kevinzs2048/FlagGems-vllm/blob/bae90d83f12775bb26f222e2e26b325405edb35d/src/flaggems_vllm/ops/topk_softmax.py), [fused MoE (int8 prefill)](https://github.com/kevinzs2048/FlagGems-vllm/blob/bae90d83f12775bb26f222e2e26b325405edb35d/src/flaggems_vllm/ops/fused_moe.py), [Radeon 8060S MoE tile table](https://github.com/kevinzs2048/FlagGems-vllm/blob/bae90d83f12775bb26f222e2e26b325405edb35d/src/flaggems_vllm/utils/configs/fused_moe_config.yaml), [dynamic int8 quant](https://github.com/kevinzs2048/FlagGems-vllm/blob/bae90d83f12775bb26f222e2e26b325405edb35d/src/flaggems_vllm/ops/scaled_int8_quant.py) |
| vllm-plugin-FL | [`5fd9a632`](https://github.com/kevinzs2048/vllm-plugin-FL/commit/5fd9a632065ce7e0e715de9f86f49bd431877f72) | [Qwen4 AMD model patches (QSA, HC, PLE, opt-in int8 lm_head)](https://github.com/kevinzs2048/vllm-plugin-FL/blob/5fd9a632065ce7e0e715de9f86f49bd431877f72/vllm_fl/models/qwen4_exp_amd.py), [W8A8 linear dispatch](https://github.com/kevinzs2048/vllm-plugin-FL/blob/5fd9a632065ce7e0e715de9f86f49bd431877f72/vllm_fl/quantization/w8a8/linear.py), [W8A8 MoE experts](https://github.com/kevinzs2048/vllm-plugin-FL/blob/5fd9a632065ce7e0e715de9f86f49bd431877f72/vllm_fl/quantization/w8a8/moe_experts.py), [AMD op bridge](https://github.com/kevinzs2048/vllm-plugin-FL/blob/5fd9a632065ce7e0e715de9f86f49bd431877f72/vllm_fl/dispatch/backends/vendor/amd/c_ops_bridge.py) |

Branch views: [FlagGems](https://github.com/kevinzs2048/FlagGems/tree/qwen4-moe-20261204) ·
[FlagGems-vllm](https://github.com/kevinzs2048/FlagGems-vllm/tree/qwen4-moe-20261204) ·
[vllm-plugin-FL](https://github.com/kevinzs2048/vllm-plugin-FL/tree/qwen4-moe-20261204)

Everything else is taken unchanged from the base image
`harbor.baai.ac.cn/flagos-app/vllm0.32.0-amd-rocm7.2.4:2.3.0-0.5.0.dev0_g814b6d3.d20261117`
(`sha256:67f9deb609e210422fbcd15794e72ca08affe3fdf101b9f70f770ce2836f2c6a`): ROCm 7.2.4, Python 3.12.13, PyTorch `2.13.0+rocm7.2`,
vLLM `0.32.0+flagos`, FlagTree `0.7.0+amd3.6`.

## Released image

```
harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w8a8-amd-tree_0.7.0_amd3.6-gems_e94848f530ba-vllm_0.32.0_flagos-plugin_5fd9a632065c-cx_0.14.1-python_3.12.13-torch_2.13.0_rocm7.2-pcp_rocm7.2.4-gpu_gfx1151-arc_amd64-driver_none:202612040528
manifest digest sha256:29c48f63ddc5049a040a70cc268e0dc3264e807ba9ae102f50788039b125cbcf   (image config / ID 02e3de63d16d)
```
Weights are distributed separately: `modelscope download --model FlagRelease/Qwen4-35B-A3B-W8A8-amd-FlagOS`.

## Results (this image, mi395, 2026-12-04)

`vllm bench serve`, random prompts, fixed lengths, `--ignore-eos`, idle host, first container start ([log](evidence/bench_first_start.txt)):

| Input-Output | Batch | TTFT | Prefill | TPOT | Decode | Output throughput |
|---|---|---:|---:|---:|---:|---:|
| 4K-1K | 1 | 1.99 s | 2055 tok/s | 23.55 ms | 42.5 tok/s | 39.3 tok/s |
| 4K-1K | 2 | 3.79 s | 2162 tok/s (total) | 29.63 ms | 33.7 tok/s/req, 67.5 total | 60.0 tok/s |
| 8K-1K | 1 | 3.55 s | 2311 tok/s | 23.63 ms | 42.3 tok/s | 36.9 tok/s |
| 8K-1K | 2 | 6.99 s | 2343 tok/s (total) | 29.38 ms | 34.0 tok/s/req, 68.1 total | 55.3 tok/s |

Functional check (`smoke-test`): device gfx1151, GPU matmul, `/v1/models`, Chinese chat answer containing 北京 —
[first start](evidence/bench_first_start.txt), [released image after rebuild with the final release.json](evidence/verify_released_image.txt).
With a warm compiler cache the released image gives 4K-1K bs=1 TTFT 1.91 s.

**Accuracy** (released image + ModelScope weights, FlagEval sampling: temperature 1.0, top_p 0.95, top_k 20, thinking on;
[how it was run](EVAL.md)): MATH-500 **93.80**, GPQA_Diamond **82.32** (FlagEval `flageval-llmeval:v1`), MMBench_en **93.00**
(1000), MMStar **80.53** (full 1500) (evalscope).
How these numbers relate to the offline (in-process) numbers of the optimization report: [TROUBLESHOOTING §5](TROUBLESHOOTING.md#5-serving-ttft-is-02-s-higher-than-the-offline-numbers).

## Layout

| Path | Content |
|---|---|
| `context/` | Release build context: `Dockerfile`, `release.json`, `serve-model`, `smoke-test`, `bench-serve`, `amd-flaggems-only.yaml`, Harbor `README.md` |
| `evidence/` | Benchmark / verification logs, host-vs-container comparison, Harbor push record, `pip freeze` of the image |
| `BUILD.md` | Rebuild the image from the forks; run the same stack on the host without Docker |
| `TROUBLESHOOTING.md` | Problems hit while packaging and serving, with fixes |
| `EVAL.md` | Accuracy evaluation: FlagEval / evalscope setup, sampling parameters, results, pitfalls |
