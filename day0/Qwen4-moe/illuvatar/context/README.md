# Qwen4-35B-A3B W4A16 on one Iluvatar MR100

This image runs vLLM with vllm-plugin-FL. Download the model from ModelScope and mount it read-only. The default entry point handles the published model's architecture names and BF16 ngram CPU offload. The image includes the launch configuration and developer materials.

## Pull the image and download the model

Run on a Linux amd64 host with Docker and the Iluvatar driver.

```bash
export IMAGE_REF="harbor.baai.ac.cn/flagrelease-public/flagrelease-qwen4-35b-a3b-w4a16-iluvatar-tree_0.7.0_iluvatar3.6-gems_27dc16d8-vllm_0.32.0_empty-plugin_11e49096-cx_none-python_3.12.11-torch_2.10.0_corex.4.5.0-pcp_corex4.5.0-gpu_mr-v100-arc_amd64-driver_none:202612040507"
docker pull "$IMAGE_REF"
export MODEL_DIR=/data/models/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS
modelscope download FlagRelease/Qwen4-35B-A3B-W4A16-iluvatar-FlagOS \
  --revision 9903519c1d8305dc2da11a37fe84acc24ecb9b04 \
  --local-dir "$MODEL_DIR"
```

## Start the server

Select an available physical GPU with `MR100_CARD`. The example uses card 6. Inference uses TP=1. The service listens on the host loopback interface.

```bash
export MR100_CARD=6
docker run -d --name qwen4-mr100 \
  --device="/dev/iluvatar${MR100_CARD}" --device=/dev/itrctl \
  --device=/dev/itrlink --device=/dev/itr_peerm_dev0 \
  --ipc=host --ulimit memlock=-1:-1 \
  -v /usr/local/corex/lib64:/hostdrv:ro \
  -v "$MODEL_DIR:/model:ro" \
  -p 127.0.0.1:8000:8000 "$IMAGE_REF"
docker logs -f qwen4-mr100
```

Cold startup includes loading all 33 shards, compiling Triton kernels and capturing decode CUDA Graphs. Once the server is ready, open a second terminal.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-w4a16","messages":[{"role":"user","content":"What is 2 plus 2? Answer with one digit."}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Runtime

The image uses COREX 4.5.0, PyTorch 2.10.0+corex.4.5.0, and vLLM 0.32.0+empty. Routed experts use symmetric INT4 weights (group size 32) and BF16 activations. The runtime uses a 4 GiB KV cache, a prefill budget of 2,048 tokens per step, and decode CUDA Graphs for batch sizes 1 through 4.

The entry point recognizes the pinned ModelScope configuration by its SHA-256. For this revision it creates a container-local model directory containing links to the mounted files and the bundled vLLM-compatible configuration. All weights are read directly from the mounted ModelScope checkpoint. Other configurations are passed to the original vLLM entry point.

This guide is available inside the image at `/opt/flagos/README.md`. The optional developer archive at `/opt/flagos/support/build-and-validation.tar.gz` contains the base build materials, source snapshots and earlier validation evidence.
