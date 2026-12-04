# Qwen4-MoE W4A8 + Smooth · Apple M5 Pro CPU · FlagOS

本版本在 Mac 上使用 **vLLM 0.24.0+cpu 和 vllm-plugin-FL** 运行 Qwen4-MoE 单请求文本生成。发布包自带 Python、PyTorch、FlagGems、FlagTree-CPU/Triton CPU 和 OpenMP。安装时直接解压，无需克隆代码仓库或安装 Python 包。

| 项目 | 本次发布 |
|---|---|
| 运行环境 | Apple M5 Pro，Mac17,9，arm64。验证机为 64 GiB 统一内存、macOS 27.0 |
| Runtime | `qwen4-moe-w4a8-m5pro-rc1`，下载大小约 351 MiB |
| 权重 | 使用单独分发的 W4A8 + Smooth 导出，约 60 GiB。专家权重采用对称 INT4，沿输入维度每 32 个权重一组；量化注意力投影采用 INT8 权重；激活动态量化为 A8；输出头使用 BF16 |
| 运行配置 | 上下文 1024 token，单请求，prefill 分块 512 token；prefill 16 线程，decode 12 线程 |

## 1. 检查 Mac，安装预编译包

在原生 arm64 终端执行。前两行预期分别输出 `arm64` 和 `Mac17,9`。首次运行 JIT 需要 clang；如缺少，运行 `xcode-select --install` 完成安装。

```bash
uname -m
sysctl -n hw.model
xcrun --find clang
```

从 [flagos-macos-runtime 的 RC1 Release](https://github.com/kevinzs2048/flagos-macos-runtime/releases/tag/qwen4-moe-w4a8-m5pro-rc1) 安装。在同一终端执行下列命令，保留 `RT` 给后续步骤使用。已安装相同版本的用户可直接使用该版本的 `RT` 进入第 2 步。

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

压缩包 SHA-256 为 `119536b36119ea573c4ddde8d699c831c1ae1581d972aed32f1c425899fdded3`。

## 2. 下载并校验模型

从 ModelScope 下载 W4A8 + Smooth 权重。[FlagRelease/Qwen4-35B-A3B-W4A8-arm-FlagOS](https://modelscope.cn/models/FlagRelease/Qwen4-35B-A3B-W4A8-arm-FlagOS)

```bash
export MODEL_REPO="FlagRelease/Qwen4-35B-A3B-W4A8-arm-FlagOS"
export MODEL_DIR="$HOME/Models/Qwen4-35B-A3B-W4A8-arm-FlagOS"
python3 -m venv "$HOME/.venvs/modelscope"
"$HOME/.venvs/modelscope/bin/python" -m pip install modelscope
"$HOME/.venvs/modelscope/bin/modelscope" download --model "$MODEL_REPO" --local_dir "$MODEL_DIR"
```

如果已有完整权重，将 `MODEL_DIR` 设为已有目录，直接执行下方校验。目录应包含配置、分片索引、13 个 safetensors 分片、`input-smoothing.safetensors` 和配套的 `tokenizer-compat/`。启动器核对元数据、Smooth 与 tokenizer 哈希，并检查每个权重分片的字节数。

```bash
"$RT/bin/flagos-qwen4" check "$MODEL_DIR"
```

预期输出为 `PASS: checkpoint metadata, Smooth, tokenizer and 13 shard sizes`。

## 3. 使用 vLLM 和 vllm-plugin-FL 推理

在第一个终端启动服务。启动器设置 `VLLM_PLUGINS=fl`，调用包内的 **vLLM serve**，使用插件的 `fl_qwen4_local` 加载器和 `CPUPhaseWorker`。模型通过 FlagGems 的 Arm 算子在 M5 Pro CPU 上执行。首次启动包含权重准备和 JIT 编译。

```bash
"$RT/bin/flagos-qwen4" serve "$MODEL_DIR"
```

在第二个终端执行。待模型列表返回 `qwen4-moe` 后，请求一次文本生成。已验证的回答为 `Paris`。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/models
curl --noproxy '*' -fsS --max-time 180 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-moe","messages":[{"role":"user","content":"What is the capital of France? Reply with just the city."}],"chat_template_kwargs":{"enable_thinking":false},"temperature":0,"max_tokens":48}'
```

## 4. 复现 batch=1 的 PP512 和 TG128

回到第一个终端，按 Ctrl-C 停止服务，释放模型占用的内存，再运行包内基准。

```bash
"$RT/bin/flagos-qwen4" bench "$MODEL_DIR"
```

| 同一 RC1 发布包的 M5 Pro CPU 实测 | PP512（token/s） | TG128（token/s） |
|---|---:|---:|
| 12 月 4 日复测，三轮中位数 | 234.19 | 29.24 |

每轮使用相同的 512 个输入 token，贪心生成 128 个 token；先预热一次，再计时三轮，逐轮核对全部 128 个输出 ID。PP512 按 512 除以首 token 时延计算，TG128 按 127 除以首末输出 token 的时间差计算。计时覆盖引擎调用，排除模型加载、分词和 HTTP。后台任务及机器温度会影响读数。

对应的源码提交、完整的 `vllm serve` 命令和发布文件导出方式见[英文 README](README.md)。精度与性能排查见[问题记录](TROUBLESHOOTING.md)。
