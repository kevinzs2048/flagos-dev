---
license: apache-2.0
language:
- zh
- en
---

# Introduction

Qwen4-35B-A3B **W8A8** (MoE multimodal, 35B total / ~3B active) deployed on **AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151)** with the **FlagOS** stack: vLLM 0.32.0 + vllm-plugin-FL + FlagGems + FlagGems-vllm, kernels compiled by FlagTree.

Model: `Qwen4MoeForConditionalGeneration` (`qwen4_moe`), 40 layers, hidden 2048 (30 GDN linear-attention + 10 QSA sparse-attention layers),
256 routed experts top-8 + 1 shared expert, hyper-connection (4 streams), 3-gram PLE embedding, vocab 248,320.
Quantization: W8A8 — int8 per-channel weights with dynamic per-token int8 activations for the experts and projections; the PLE table stays BF16.

Deployment: single GPU (integrated, unified memory), graph mode (`FULL_AND_PIECEWISE`), every model operator dispatched to FlagGems / FlagGems-vllm Triton kernels (`VLLM_FL_STRICT=1`).

### Integrated Deployment
- Out-of-the-box inference scripts with pre-configured hardware and software parameters (`serve-model`, `smoke-test`, `bench-serve` inside the image)
- Released **FlagOS-AMD** container image supporting deployment within minutes
### Consistency Validation
- Rigorously evaluated through benchmark testing: results from the FlagOS software stack are compared against native stacks on public benchmarks.

# Evaluation Results
## Benchmark Result

| Metrics | Qwen4-35B-A3B-Nvidia-Origin | Qwen4-35B-A3B-W8A8-AMD-FlagOS |
|---|---|---|
| MATH-500 | - | **93.80%** |
| GPQA_Diamond | - | **82.32%** |
| MMBench_en | - | **93.00%** |
| MMStar | - | **80.53%** |

> Evaluated on 2026-12-04/05 against this image serving the ModelScope weights, sampling `temperature=1.0, top_p=0.95,
> top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`, thinking on. MATH-500 (500) and GPQA_Diamond (198,
> strict-match) with the FlagEval image `flageval-llmeval:v1`; MMBench_en (1000) and MMStar (full 1500) with evalscope
> 1.11.1. 0 timeouts, 0 refusals. Method and raw results:
> [EVAL.md](https://github.com/kevinzs2048/flagos-dev/blob/main/day0/Qwen4-moe/amd/EVAL.md).

## Performance (single stream, this image, measured 2026-12-04 on an idle host)

`vllm bench serve`, random prompts, fixed input/output lengths, `--ignore-eos`, one warm-up round, then 4 requests per
concurrency slot; TTFT = time to first token, TPOT = time per output token after the first.

| Input-Output | Batch (concurrency) | TTFT | Prefill | TPOT | Decode | Output throughput |
|---|---|---:|---:|---:|---:|---:|
| 4K-1K | bs=1 | 1.99 s | 2055 tok/s | 23.55 ms | 42.5 tok/s | 39.3 tok/s |
| 4K-1K | bs=2 | 3.79 s | 2162 tok/s (total) | 29.63 ms | 33.7 tok/s/req, 67.5 total | 60.0 tok/s |
| 8K-1K | bs=1 | 3.55 s | 2311 tok/s | 23.63 ms | 42.3 tok/s | 36.9 tok/s |
| 8K-1K | bs=2 | 6.99 s | 2343 tok/s (total) | 29.38 ms | 34.0 tok/s/req, 68.1 total | 55.3 tok/s |

For reference, AMD's own vLLM 0.32.0 image (`rocm/vllm`, ROCm 10.2.0) on the same host and checkpoint: decode 12.4 tok/s (bs=1),
prefill 896 tok/s at 4K.

# User Guide

## Environment Setup

### Host Environment

| Item | Version / Spec |
|---|---|
| Hardware (GPU) | AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151, 40 CU), 128 GB unified memory (96 GiB GPU carve-out in BIOS) |
| Operating System | Ubuntu 26.04 LTS (x86_64), kernel 7.0.0-44-generic |
| Driver | in-kernel amdgpu (no DKMS); `/dev/kfd` and `/dev/dri` present |
| Container runtime | Docker or Podman |
| Base image | `harbor.baai.ac.cn/flagos-app/vllm0.32.0-amd-rocm7.2.4:2.3.0-0.5.0.dev0_g814b6d3.d20261117` (`sha256:67f9deb6…`) |
| ROCm / Python / PyTorch (in image) | 7.2.4 / 3.12.13 / `2.13.0+rocm7.2` |
| vLLM | `0.32.0+flagos` (v0.32.0, from the base image) |

The base-image digest is recorded in `/opt/flagos/release.json` inside the image; the complete Python package list
is `/opt/flagos-pip-freeze.txt`.

## Operation Steps

### Download FlagOS Image
```bash
docker pull harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w8a8-amd-tree_0.7.0_amd3.6-gems_e94848f530ba-vllm_0.32.0_flagos-plugin_5fd9a632065c-cx_0.14.1-python_3.12.13-torch_2.13.0_rocm7.2-pcp_rocm7.2.4-gpu_gfx1151-arc_amd64-driver_none:202612040528
# digest sha256:29c48f63ddc5049a040a70cc268e0dc3264e807ba9ae102f50788039b125cbcf
# (pin by digest: docker pull harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w8a8-amd-tree_0.7.0_amd3.6-gems_e94848f530ba-vllm_0.32.0_flagos-plugin_5fd9a632065c-cx_0.14.1-python_3.12.13-torch_2.13.0_rocm7.2-pcp_rocm7.2.4-gpu_gfx1151-arc_amd64-driver_none@sha256:29c48f63ddc5049a040a70cc268e0dc3264e807ba9ae102f50788039b125cbcf)
```

### Download Open-source Model Weights
```bash
pip install modelscope
modelscope download --model FlagRelease/Qwen4-35B-A3B-W8A8-amd-FlagOS --local_dir /data/models/Qwen4-35B-A3B-W8A8
```
The directory (~74 GB) must contain `config.json`, the safetensors shards and `tokenizer-compat/` (the server uses it as tokenizer).

### Start the Container
```bash
docker run -d --name qwen4-35b-a3b-w8a8 \
    --network=host --ipc=host \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --security-opt seccomp=unconfined \
    -v /data/models/Qwen4-35B-A3B-W8A8:/models/Qwen4-35B-A3B-W8A8:ro \
    -v /data/flagos-cache:/root/.cache \
    -v /data/flagos-triton:/root/.triton \
    harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w8a8-amd-tree_0.7.0_amd3.6-gems_e94848f530ba-vllm_0.32.0_flagos-plugin_5fd9a632065c-cx_0.14.1-python_3.12.13-torch_2.13.0_rocm7.2-pcp_rocm7.2.4-gpu_gfx1151-arc_amd64-driver_none:202612040528
docker logs -f qwen4-35b-a3b-w8a8      # wait for "Application startup complete"
```
The image entrypoint `serve-model` starts the server (below). The two cache mounts keep the compiled Triton kernels:
the **first start takes ~14 min** (kernel compilation + CUDA-graph capture, 850 s measured); later starts reuse the cache.
Extra `vllm serve` flags can be appended after the image name; `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `PORT`,
`SERVED_MODEL_NAME` and `MODEL` are honoured as environment variables (`-e`).

### Start the Inference Server
`serve-model` runs (all variables are already set in the image):

```bash
export VLLM_PLUGINS=fl USE_FLAGGEMS=1 GEMS_VENDOR=amd
export VLLM_FL_CONFIG=/opt/flagos/amd-flaggems-only.yaml
export VLLM_FL_USE_FLAGGEMS_ATTN=1 VLLM_FL_STRICT=1
export VLLM_FL_FLAGOS_BLACKLIST=__no_blacklist__ VLLM_FL_GEMS_FORCE_OPS=add,cos

vllm serve /models/Qwen4-35B-A3B-W8A8 \
    --served-model-name Qwen4-35B-A3B-W8A8 --host 0.0.0.0 --port 8000 \
    --dtype bfloat16 --gpu-memory-utilization 0.9 \
    --max-model-len 32768 --max-num-seqs 8 \
    --no-enable-prefix-caching --engram-config '{"cpu_offload": false}' \
    --limit-mm-per-prompt '{"image":4,"video":0}'
```

> Startup log contains four `Error parsing config for .../tokenizer-compat` lines; they are harmless (vLLM probes
> the tokenizer directory for a model config and falls back).
> Optional (changes numerics, off by default): `-e VLLM_FL_LMHEAD_INT8=1` runs the lm_head as int8 (decode bs=1 23.5 -> 21.6 ms).

## Service Invocation
### Invocation Script (Text)
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-W8A8",
    "messages": [{"role": "user", "content": "中国的首都是哪里？"}],
    "max_tokens": 128,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```
Expected: an answer containing `北京`.

### Self-check and Benchmark (inside the container)
```bash
docker exec qwen4-35b-a3b-w8a8 smoke-test                         # GPU arch, matmul, /v1/models, one answer -> SMOKE_OK
docker exec qwen4-35b-a3b-w8a8 bench-serve "4096:1024 8192:1024" "1 2"   # reproduces the performance table
```

### AnythingLLM Integration Guide

#### 1. Download & Install

- Visit the official site: https://anythingllm.com/
- Choose the appropriate version for your OS (Windows/macOS/Linux)
- Follow the installation wizard to complete the setup

#### 2. Configuration

- Launch AnythingLLM
- Open settings (bottom left, fourth tab)
- Configure core LLM parameters (provider "Generic OpenAI", base URL `http://<host>:8000/v1`, model `Qwen4-35B-A3B-W8A8`)
- Click "Save Settings" to apply changes

#### 3. Model Interaction

- After model loading is complete:
- Click **"New Conversation"**
- Enter your question (e.g., "Explain the basics of quantum computing")
- Click the send button to get a response

# Technical Overview
**FlagOS** is a fully open-source system software stack designed to unify the "model–system–chip" layers and foster an open, collaborative ecosystem. It enables a "develop once, run anywhere" workflow across diverse AI accelerators, unlocking hardware performance, eliminating fragmentation among vendor-specific software stacks, and substantially lowering the cost of porting and maintaining AI workloads. With core technologies such as the **FlagScale**, together with vllm-plugin-fl, distributed training/inference framework, **FlagGems** universal operator library, **FlagCX** communication library, and **FlagTree** unified compiler, the **FlagRelease** platform leverages the **FlagOS** stack to automatically produce and release various combinations of <chip + open-source model>. This enables efficient and automated model migration across diverse chips, opening a new chapter for large model deployment and application.
## FlagGems
FlagGems is a high-performance, generic operator library implemented in [Triton](https://github.com/openai/triton) language. It is built on a collection of backend-neutral kernels that aims to accelerate LLM (Large-Language Models) training and inference across diverse hardware platforms.
## FlagTree
FlagTree is an open source, unified compiler for multiple AI chips project dedicated to developing a diverse ecosystem of AI chip compilers and related tooling platforms, thereby fostering and strengthening the upstream and downstream Triton ecosystem. Currently in its initial phase, the project aims to maintain compatibility with existing adaptation solutions while unifying the codebase to rapidly implement single-repository multi-backend support.
## FlagScale and vllm-plugin-fl
Flagscale is a comprehensive toolkit designed to support the entire lifecycle of large models. It builds on the strengths of several prominent open-source projects, including [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) and [vLLM](https://github.com/vllm-project/vllm), to provide a robust, end-to-end solution for managing and scaling large models.
vllm-plugin-fl is a vLLM plugin built on the FlagOS unified multi-chip backend, to help flagscale support multi-chip on vllm framework.
## FlagCX
FlagCX is a scalable and adaptive cross-chip communication library. It serves as a platform where developers, researchers, and AI engineers can collaborate on various projects, contribute to the development of cutting-edge AI solutions, and share their work with the global community.

## FlagEval Evaluation Framework
FlagEval is a comprehensive evaluation system and open platform for large models launched in 2023. It aims to establish scientific, fair, and open benchmarks, methodologies, and tools to help researchers assess model and training algorithm performance. It features:
- **Multi-dimensional Evaluation**: Supports 800+ model evaluations across NLP, CV, Audio, and Multimodal fields, covering 20+ downstream tasks including language understanding and image-text generation.
- **Industry-Grade Use Cases**: Has completed horizontal evaluations of mainstream large models, providing authoritative benchmarks for chip-model performance validation.

# Contributing

We warmly welcome global developers to join us:

1. Submit Issues to report problems
2. Create Pull Requests to contribute code
3. Improve technical documentation
4. Expand hardware adaptation support

# License
The model weights are derived from Qwen/Qwen4-35B-A3B and are open-sourced under the Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0.txt
