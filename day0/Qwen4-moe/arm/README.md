# Qwen4-MoE W4A8 + Smooth on Apple M5 Pro with FlagOS

Run Qwen4-MoE text generation on the Apple M5 Pro CPU using **vLLM 0.24.0+cpu and vllm-plugin-FL**. The native release includes Python, PyTorch, FlagGems, FlagTree-CPU/Triton CPU, and OpenMP. Download and extract the runtime to install it. Model weights are distributed separately.

| Item | Release details |
|---|---|
| Tested host | Apple M5 Pro (`Mac17,9`), arm64, 64 GiB unified memory, macOS 27.0 |
| Runtime | `qwen4-moe-w4a8-m5pro-rc1`, approximately 351 MiB to download |
| Checkpoint | W4A8 + Smooth export, approximately 60 GiB on disk. Expert weights use symmetric INT4 in groups of 32 along the input dimension. Quantized attention projections use INT8 weights. Activations are dynamically quantized to INT8. The output head uses BF16. |
| Serving configuration | One request at a time, 1,024-token context, 512-token prefill chunks, 16 prefill threads and 12 decode threads |

## 1. Install the native runtime

Run these commands in a native arm64 terminal. The first two should print `arm64` and `Mac17,9`. The third locates Clang for first-run JIT compilation. If Clang is missing, run `xcode-select --install` and complete the installation.

```bash
uname -m
sysctl -n hw.model
xcrun --find clang
```

Download the archive and checksum from the [RC1 release](https://github.com/kevinzs2048/flagos-macos-runtime/releases/tag/qwen4-moe-w4a8-m5pro-rc1). Run the commands below in the same terminal so that `RT` remains available for the next steps. If RC1 is already installed, set `RT` to its installation directory and go to step 2.

```bash
export TAG=qwen4-moe-w4a8-m5pro-rc1
export RT="$HOME/Library/FlagOS/$TAG"
(
  set -eu
  asset="flagos-${TAG}.tar.gz"
  url="https://github.com/kevinzs2048/flagos-macos-runtime/releases/download/$TAG"
  mkdir -p "$HOME/Downloads/$TAG" "$HOME/Library/FlagOS"
  cd "$HOME/Downloads/$TAG"
  curl -fL --retry 3 -O "$url/$asset"
  curl -fL --retry 3 -O "$url/$asset.sha256"
  shasum -a 256 -c "$asset.sha256"
  mkdir "$RT"
  tar -xzf "$asset" -C "$RT"
)
```

Archive SHA-256: `119536b36119ea573c4ddde8d699c831c1ae1581d972aed32f1c425899fdded3`.

## 2. Download and verify the model checkpoint

Download the W4A8 + Smooth checkpoint from ModelScope. [Qwen4-35B-A3B-W4A8-arm-FlagOS](https://modelscope.cn/models/FlagRelease/Qwen4-35B-A3B-W4A8-arm-FlagOS)

```bash
export MODEL_REPO="FlagRelease/Qwen4-35B-A3B-W4A8-arm-FlagOS"
export MODEL_DIR="$HOME/Models/Qwen4-35B-A3B-W4A8-arm-FlagOS"
python3 -m venv "$HOME/.venvs/modelscope"
"$HOME/.venvs/modelscope/bin/python" -m pip install modelscope
"$HOME/.venvs/modelscope/bin/modelscope" download --model "$MODEL_REPO" --local_dir "$MODEL_DIR"
```

If you already have the complete checkpoint, set `MODEL_DIR` to its existing directory and skip the download. Keep the model configuration, shard index, all 13 safetensors shards, `input-smoothing.safetensors`, and the matching `tokenizer-compat/` directory together. The launcher checks hashes for the checkpoint metadata, smoothing data, and tokenizer files. It checks each weight shard by size.

```bash
"$RT/bin/flagos-qwen4" check "$MODEL_DIR"
```

Expected output: `PASS: checkpoint metadata, Smooth, tokenizer and 13 shard sizes`.

## 3. Serve a request with vLLM and vllm-plugin-FL

Start the server in the first terminal. The launcher sets `VLLM_PLUGINS=fl` and starts the bundled `vllm serve` command with the plugin’s `fl_qwen4_local` checkpoint loader and `CPUPhaseWorker`. FlagGems supplies Arm kernels for inference on the M5 Pro CPU. Allow time for weight preparation and JIT compilation on first launch.

```bash
"$RT/bin/flagos-qwen4" serve "$MODEL_DIR"
```

### Run the vLLM CLI directly

Use the block below as an alternative to the one-line launcher above. Run it in the first terminal after the checkpoint check in step 2, with `RT` and `MODEL_DIR` still set. Start one server only.

RC1 ships the vLLM CLI as a Python module. The shell function named `vllm` below invokes that module using the bundled interpreter. The surrounding subshell limits the runtime settings to this server. The environment and serving arguments match the RC1 launcher.

```bash
(
  set -eu
  export PYTHONHOME="$RT/python" PYTHONPATH="$RT/python/lib/python3.11/site-packages" PYTHONNOUSERSITE=1
  export DYLD_LIBRARY_PATH="$RT/lib:$RT/python/lib:$PYTHONPATH/torch/lib"
  export FLAGGEMS_ARM_NATIVE_LIBRARY="$RT/lib/libminicpm15_g32.dylib" TRITON_LOCAL_LIBOMP_PATH="$RT"
  export VLLM_PLUGINS=fl FL_CPU_UNIPROC=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
  export VLLM_CPU_OMP_THREADS_BIND=nobind OMP_NUM_THREADS=8 KMP_BLOCKTIME=1
  export FL_CPU_PREFILL_THREADS=16 FL_CPU_DECODE_THREADS=12 FLAGGEMS_VENDOR=arm FL_ARM_NATIVE=1
  export FL_QWEN4_ARM=1 FL_ARM_OPERATOR_BACKEND=raw TRITON_CPU_BACKEND=1 TRITON_BACKENDS_IN_TREE=1
  export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
  cache=${FLAGOS_CACHE_DIR:-"$HOME/Library/Caches/FlagOS/qwen4-moe-w4a8-m5pro-rc1"}
  export TRITON_CACHE_DIR="$cache/triton" VLLM_CACHE_ROOT="$cache/vllm" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
  vllm() { "$RT/python/bin/python3.11" -s -m vllm.entrypoints.cli.main "$@"; }
  vllm serve "$MODEL_DIR" \
    --host 127.0.0.1 --port 8000 --served-model-name qwen4-moe \
    --tokenizer "$MODEL_DIR/tokenizer-compat" --load-format fl_qwen4_local \
    --worker-cls vllm_fl.worker.cpu_phase_worker.CPUPhaseWorker \
    --dtype bfloat16 --max-model-len 1024 --max-num-seqs 1 \
    --max-num-batched-tokens 512 --no-enable-prefix-caching --enforce-eager \
    --distributed-executor-backend uni --kv-cache-memory-bytes 134217728 \
    --disable-log-stats --enable-chunked-prefill --generation-config vllm
)
```

The startup log includes `Platform plugin fl is activated` when vLLM selects the plugin.

### Send a request

In a second terminal, query the model list. Once it returns `qwen4-moe`, send the chat request below. The release validation returned `Paris`.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/models
curl --noproxy '*' -fsS --max-time 180 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-moe","messages":[{"role":"user","content":"What is the capital of France? Reply with just the city."}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":48}'
```

## 4. Measure PP512 and TG128 at batch size 1

In the first terminal, press Ctrl-C to stop the server and release the model memory. Then run the benchmark.

```bash
"$RT/bin/flagos-qwen4" bench "$MODEL_DIR"
```

| Apple M5 Pro CPU, RC1 | PP512 (tokens/s) | TG128 (tokens/s) |
|---|---:|---:|
| December 4, 2026 retest, median of three requests | 234.19 | 29.24 |

The benchmark runs one warmup request followed by three timed requests. Each uses the same 512 input token IDs and generates 128 output tokens with greedy decoding. It checks all 128 output IDs against the packaged reference on every run.

PP512 is 512 divided by the time to the first output token. TG128 is 127 divided by the elapsed time between the first and last output tokens. Both measure direct engine calls and exclude model loading, tokenization, and HTTP. Background CPU activity and thermal conditions can affect the results.

## Source and release records

| Component | Source used on M5 Pro |
|---|---|
| vllm-plugin-FL | [Model registration, local checkpoint loader and CPU forward path](https://github.com/kevinzs2048/vllm-plugin-FL/tree/33030ebefcd88ca875ced147e1e843072dc8aebf/vllm_fl) |
| FlagGems | [Arm kernels, Smooth A8 packing and routed experts](https://github.com/kevinzs2048/FlagGems/tree/ed079bcea53483ee115d926ab9639e17a54ed7af/src/flag_gems/runtime/backend/_arm). The ordered BF16 projection includes a [native SME leaf called through TLE Raw](https://github.com/kevinzs2048/FlagGems/blob/ed079bcea53483ee115d926ab9639e17a54ed7af/src/flag_gems/runtime/backend/_arm/tle_raw/csrc/ordered_bf16_sme.cpp). |
| flagos-macos-runtime | [Shell launcher](https://github.com/kevinzs2048/flagos-macos-runtime/blob/546cca7c293d7d0c6ebe836ec9f969da05855d66/bin/flagos-qwen4), [vLLM serving and benchmark code](https://github.com/kevinzs2048/flagos-macos-runtime/blob/546cca7c293d7d0c6ebe836ec9f969da05855d66/share/qwen4/run.py), [RC1 component manifest](https://github.com/kevinzs2048/flagos-macos-runtime/blob/546cca7c293d7d0c6ebe836ec9f969da05855d66/share/qwen4/components.json) |

The manifest records the original build bases and packaged tree hashes. The linked commits above capture the adapted source on the `qwen4-moe-arm` branches. RC1 reuses the packaged vLLM 0.24.0+cpu and FlagTree-CPU/Triton 3.7.2+gitbdada74a. Compiled libraries ship in the release archive.

[中文安装与推理](README.zh-CN.md) · [Accuracy, performance and troubleshooting](TROUBLESHOOTING.md) · [Timed RC1 benchmark records](benchmark.jsonl)

### Optional artifact export using BuildKit

Release engineering can use the [Dockerfile](Dockerfile) to download the published archive and checksum to a local directory. From this directory run the command below. BuildKit verifies both asset digests. Extract the archive on the M5 Pro and continue with step 2. Inference runs natively on macOS.

```bash
docker buildx build --output type=local,dest=./dist .
```
