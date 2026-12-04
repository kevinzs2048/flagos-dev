---
license: apache-2.0
language:
- zh
- en
---

# Qwen4-35B-A3B W4A16 on one Iluvatar MR100

## Introduction

This release serves the W4A16 Qwen4-35B-A3B checkpoint on **one 32 GiB Iluvatar MR100 (MR-V100), TP=1**, using vLLM and vllm-plugin-FL. The published model declares `Qwen4MoeForConditionalGeneration`. It has 40 layers, hidden size 2,048, 256 routed experts with top-8 routing, and a 3-gram embedding. The server runs in language-model-only mode. Routed experts use symmetric 4-bit weights (group size 32) and BF16 activations. BF16 ngram embeddings use pinned CPU memory.

## Release files and source code

[Start vLLM](#4-start-the-vllm-inference-server) · [Call the API](#service-invocation) · [Build the image](BUILD.md) · [Base Dockerfile](base/Dockerfile) · [Release Dockerfile](context/Dockerfile) · [Troubleshooting](TROUBLESHOOTING.md)

The three operator and integration packages in the Harbor image come from the following commits on `release/mr100-w4a16-r2` in the **kevinzs2048 forks**. The table links to the source used to build each wheel. The build manifest also records the corresponding tree and wheel hashes. [Wheel manifest](base/release.json)

| Component | Commit in Harbor r2 | Where to inspect the changes |
|---|---|---|
| FlagGems | [`27dc16d8`](https://github.com/kevinzs2048/FlagGems/commit/27dc16d89b79fc587ee355e29802bb684cef5014) | [MR100 projection and TLE operators](https://github.com/kevinzs2048/FlagGems/tree/27dc16d89b79fc587ee355e29802bb684cef5014/src/flag_gems/runtime/backend/_iluvatar/ops), [W4A16 expert layout](https://github.com/kevinzs2048/FlagGems/blob/27dc16d89b79fc587ee355e29802bb684cef5014/src/flag_gems/runtime/backend/_iluvatar/ops/qwen4_expert_layout.py) |
| FlagGems-vllm | [`5cb76c67`](https://github.com/kevinzs2048/FlagGems-vllm/commit/5cb76c67344b075b5dab90398e4aaeafcf201f56) | [Iluvatar QSA union](https://github.com/kevinzs2048/FlagGems-vllm/blob/5cb76c67344b075b5dab90398e4aaeafcf201f56/src/flaggems_vllm/ops/qwen4/qsa_union_iluvatar.py), [sparse paged attention](https://github.com/kevinzs2048/FlagGems-vllm/blob/5cb76c67344b075b5dab90398e4aaeafcf201f56/src/flaggems_vllm/ops/qwen4/qsa_sparse_paged_attention.py) |
| vllm-plugin-FL | [`11e49096`](https://github.com/kevinzs2048/vllm-plugin-FL/commit/11e490963dd8741b8e54a931990a90702cbbcd7a) | [W4A16 group-32 decode dispatch](https://github.com/kevinzs2048/vllm-plugin-FL/blob/11e490963dd8741b8e54a931990a90702cbbcd7a/vllm_fl/patches/qwen4_g32_decode.py), [expert layout and CUDA Graph selection](https://github.com/kevinzs2048/vllm-plugin-FL/blob/11e490963dd8741b8e54a931990a90702cbbcd7a/vllm_fl/patches/qwen4_expert_layout.py) |

**Post-release review.** The plugin's `review/mr100-w4a16-r2` branch preserves the COREX C++/CUDA sources and build script for the two expert libraries already shipped as binaries. A second commit fixes startup in a Triton-only configuration. The Harbor image uses the plugin commit in the table. [Native source and build script](https://github.com/kevinzs2048/vllm-plugin-FL/tree/786a4c11f0674ca7dd6655ee25860404e1c84b08/csrc/iluvatar/qwen4_w4a16) · [Triton-only fix and regression test](https://github.com/kevinzs2048/vllm-plugin-FL/commit/87b47b057b2026527d2db0874da426893de35dfc) · [Candidate validation](evidence/review-validation.json)

The deployment recipe was archived in the private auto-day0 fork. All files needed to follow the deployment guide are available here. [auto-day0 provenance, collaborator access required](https://github.com/kevinzs2048/auto-day0/commit/9c294566e1c1f1252a8a7fa90202c3bcb4a42fab)

## Evaluation results

Each request used 4,096 input tokens and generated 1,024 output tokens through the HTTP API. Each concurrency was warmed up before one timed run. B2 decode counts tokens from both streams during their shared decode interval. End-to-end output throughput includes the wait for the first token.

| Batch | Time to first token per request (s) | Decode (tok/s) | End-to-end output (tok/s) |
|---|---|---:|---:|
| 1 | 2.07 | 49.22 | 44.80 |
| 2 | 2.94 / 4.70 | 77.18 | 65.67 |

All three output streams matched the earlier run on the same ModelScope weights for all 1,024 tokens per stream at fixed request order. The r2 validation covered inference and throughput. MATH-500 and GPQA-Diamond scores for this specific image are unmeasured. [Benchmark measurements](evidence/online-results.json)

## User guide

### Environment

| Component | Release configuration |
|---|---|
| Host | Linux x86_64, Iluvatar driver 5.0.0, COREX driver libraries under `/usr/local/corex/lib64` |
| Runtime | COREX 4.5.0, Python 3.12.11, PyTorch 2.10.0+corex.4.5.0, FlagTree 0.7.0+iluvatar3.6 |
| vLLM | 0.32.0+empty, `5df63a7203cd` |
| vllm-plugin-FL | `11e490963dd8741b8e54a931990a90702cbbcd7a` |
| FlagGems | `27dc16d89b79fc587ee355e29802bb684cef5014` |
| FlagGems-vllm | `5cb76c67344b075b5dab90398e4aaeafcf201f56` |
| Weights | 33 safetensors shards from the pinned ModelScope revision, mounted read-only at `/model` |
| Container name | `qwen4-mr100` |
| API model name | `qwen4-w4a16` |

### 1. Download the FlagOS image

Harbor tag:

```text
harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w4a16-iluvatar-tree_0.7.0_iluvatar3.6-gems_27dc16d8-vllm_0.32.0_empty-plugin_11e49096-cx_none-python_3.12.11-torch_2.10.0_corex.4.5.0-pcp_corex4.5.0-gpu_mr-v100-arc_amd64-driver_none:202612040507
```

For a registry installation, log in with an authorized Harbor account and pull the exact published manifest.

```bash
docker login harbor.baai.ac.cn
export IMAGE_REF="harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w4a16-iluvatar-tree_0.7.0_iluvatar3.6-gems_27dc16d8-vllm_0.32.0_empty-plugin_11e49096-cx_none-python_3.12.11-torch_2.10.0_corex.4.5.0-pcp_corex4.5.0-gpu_mr-v100-arc_amd64-driver_none@sha256:bc46c4a86069b75e9752f199fa91f5f309db88e697a5bdbf63d1b699abcb83d3"
docker pull "$IMAGE_REF"
```

For an offline installation, load the archive and select its local tag in the same host shell.

```bash
docker load -i mr100-w4a16-fl-r2.docker.tar.gz
export IMAGE_REF=flagos/qwen4-mr100-w4a16:20261204-r2
```

### 2. Download the model from ModelScope

```bash
export MODEL_DIR=/data/models/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS
modelscope download FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS \
  --revision 9903519c1d8305dc2da11a37fe84acc24ecb9b04 \
  --local-dir "$MODEL_DIR"
```

### 3. Start the container

Run the next two steps in the same host shell. Select an available physical GPU. This example selects card 6 and exposes one GPU in the container. The HTTP port binds to the host loopback address.

```bash
export MR100_CARD=6
docker run -d --name qwen4-mr100 \
  --device="/dev/iluvatar${MR100_CARD}" --device=/dev/itrctl \
  --device=/dev/itrlink --device=/dev/itr_peerm_dev0 \
  --ipc=host --ulimit memlock=-1:-1 \
  -v /usr/local/corex/lib64:/hostdrv:ro \
  -v "$MODEL_DIR:/model:ro" \
  -p 127.0.0.1:8000:8000 \
  --entrypoint sleep "$IMAGE_REF" infinity
```

### 4. Start the vLLM inference server

Run this on the host. It starts vLLM inside the container and sends server output to `docker logs`.

```bash
docker exec -d qwen4-mr100 bash -c \
  'exec /opt/flagos/bin/image-entrypoint >/proc/1/fd/1 2>/proc/1/fd/2'
docker logs -f qwen4-mr100
```

For a one-command launch, end the preceding `docker run` command with `"$IMAGE_REF"` in place of `--entrypoint sleep "$IMAGE_REF" infinity`. The default entry point then starts the same vLLM service automatically. Use one launch method per container.

**Expanded vLLM command.** For the pinned checkpoint, the entry point creates a temporary `MODEL_PATH` that links to the mounted weight files and the included compatibility configuration. It then runs `/opt/flagos/bin/serve-model`. The following is the actual command executed by that script after it sets the runtime environment. `"$@"` forwards additional entry-point arguments.

```bash
exec vllm serve "${MODEL_PATH:-/model}" \
  --served-model-name qwen4-w4a16 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-num-seqs 4 \
  --max-model-len 33792 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization .95 \
  --kv-cache-memory-bytes 4294967296 \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --language-model-only \
  --moe-backend triton \
  --engram-config '{"cpu_offload":true}' \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  "$@"
```

| Runtime setting | Value |
|---|---|
| Plugin and backend | `VLLM_PLUGINS=fl`, `GEMS_VENDOR=iluvatar` |
| GPU inside the container | `CUDA_VISIBLE_DEVICES=0` |
| FL operator exclusions | `VLLM_FL_FLAGOS_BLACKLIST=sort,sort_stable,slice` |
| MR100 kernel settings | `VLLM_FL_MR100_NATIVE=1`, `MR100_TLE_TRIAL=1`, `MR100_TLE_QSA_TRIAL=1` |
| Decode CUDA Graphs | `FULL_DECODE_ONLY`, batch sizes 1, 2, 3 and 4 |

Cold startup loads 33 weight shards, warms up Triton kernels and captures CUDA Graphs. Wait for `Application startup complete` before sending requests. To inspect both launch scripts and all environment switches directly:

```bash
docker run --rm --entrypoint cat "$IMAGE_REF" \
  /opt/flagos/bin/image-entrypoint /opt/flagos/bin/serve-model
```

### Startup time and persistent compiler caches

The following measurements used two fresh containers on the same MR100 with the same image digest, 33-shard checkpoint, physical card and launch arguments. Timing starts when Docker starts the container and ends at the vLLM log message `Application startup complete`. Each condition was measured once. The first start used the files shipped in the image. The second container mounted Triton and FlagGems caches saved after the first run. Host filesystem page caches were not cleared.

| Time (seconds) | Fresh container, image caches | Fresh container, saved caches |
|---|---:|---:|
| Container start to API ready | 464.7 | 197.4 |
| Container start to first observed HTTP 200 on /health | 466.5 | 197.9 |
| Model loading | 135.7 | 135.0 |
| Engine initialization, including CUDA Graph capture | 298.2 | 30.8 |
| CUDA Graph capture alone | 68.0 | 13.0 |

The observed change in time to readiness was 267.3 seconds faster with the saved caches. Model loading and CUDA Graph capture recur when a new vLLM process starts. Graph capture is part of the engine initialization time in the table. The HTTP probe interval can add a few seconds to the observed HTTP time. [Timing records](evidence/startup-cache/timings.json)

To reuse caches across container replacements, choose a writable host directory dedicated to this image revision. Before the first run with bind mounts, seed the two directories from the image. The image already includes Triton cache files.

```bash
export CACHE_DIR=/data/flagos-cache/qwen4-mr100-20261204-r2
mkdir -p "$CACHE_DIR"
docker run --rm --entrypoint bash -v "$CACHE_DIR:/seed" "$IMAGE_REF" -ceu '
  mkdir -p /seed/triton /seed/flaggems
  cp -an /root/.triton/cache/. /seed/triton/
  cp -an /root/.flaggems/. /seed/flaggems/
'
```

Add these two options before the image reference in the server's `docker run` command, on both the first and subsequent runs:

```text
-v "$CACHE_DIR/triton:/root/.triton/cache" \
-v "$CACHE_DIR/flaggems:/root/.flaggems" \
```

Stopping and starting the same container preserves its writable layer. With the two-step `sleep infinity` launch, run the server command in step 4 again after a container restart.

## Service invocation

Run these commands on the host. The published image answered this request with `北京`. [Captured response](evidence/harbor-readme/chat.json)

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-w4a16","messages":[{"role":"user","content":"中国的首都是哪里？请只回答城市名。"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Model and image contents

The pinned configuration uses published Qwen4 MoE architecture identifiers. The image maps these to the Qwen4 Exp identifiers supported by this vLLM build and preserves BF16 ngram CPU offload. Model files remain read-only on the host. The image includes an offline quick-start at `/opt/flagos/README.md` and the developer archive at `/opt/flagos/support/build-and-validation.tar.gz`.

The ModelScope model card lists Apache 2.0 for the model weights. [Model card](https://modelscope.cn/models/FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS)
