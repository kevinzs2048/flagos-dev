# Build and run

## 1. Build the release image

Inputs: the FlagOS AMD base image and three wheels built from the `qwen4-moe-20261204` branches of the kevinzs2048 forks.
Commands as run on the mi395 build host (Podman; Docker works the same way).

```bash
# base image (pin by digest)
podman pull harbor.baai.ac.cn/flagos-app/vllm0.32.0-amd-rocm7.2.4:2.3.0-0.5.0.dev0_g814b6d3.d20261117
BASE=harbor.baai.ac.cn/flagos-app/vllm0.32.0-amd-rocm7.2.4@sha256:67f9deb609e210422fbcd15794e72ca08affe3fdf101b9f70f770ce2836f2c6a

# wheels from the published commits (pure Python; any Python 3.12 with setuptools)
mkdir -p ctx/wheelhouse src
for r in FlagGems FlagGems-vllm vllm-plugin-FL; do
  git clone --branch qwen4-moe-20261204 https://github.com/kevinzs2048/$r.git src/$r
  pip wheel --no-deps --no-build-isolation -w ctx/wheelhouse src/$r
done
#   FlagGems       e94848f530bad30659440b40a7e2d719c52b9da6 -> flag_gems-0.0.0-py3-none-any.whl
#   FlagGems-vllm  bae90d83f12775bb26f222e2e26b325405edb35d -> flaggems_vllm-0.1.0-py3-none-any.whl
#   vllm-plugin-FL 5fd9a632065ce7e0e715de9f86f49bd431877f72 -> vllm_plugin_fl-0.0.0-py3-none-any.whl

# build context = this directory's context/ + the wheelhouse
cp context/{Dockerfile,release.json,amd-flaggems-only.yaml,serve-model,smoke-test,bench-serve} ctx/
podman build --network host --build-arg BASE=$BASE -t flagos-amd-qwen4-w8a8:candidate -f ctx/Dockerfile ctx
```

The Dockerfile only does `pip install --no-deps --force-reinstall` of the three wheels into the base image's `/flagos` venv,
copies the launcher / test scripts and `release.json`, and sets the FL runtime environment. Build time is under a minute.

Acceptance before pushing (on a gfx1151 host, weights mounted at `/models/Qwen4-35B-A3B-W8A8`):

```bash
podman run -d --name t --network host --ipc=host --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined -v /data/models/Qwen4-35B-A3B-W8A8:/models/Qwen4-35B-A3B-W8A8:ro \
  -v /data/flagos-triton:/root/.triton -v /data/flagos-cache:/root/.cache flagos-amd-qwen4-w8a8:candidate
until curl -sf localhost:8000/health; do sleep 10; done           # first start ~14 min
podman exec t smoke-test                                           # -> SMOKE_OK
podman exec t bench-serve "4096:1024 8192:1024" "1 2"              # performance table
```

Naming and push follow the Harbor rules of the FlagOS packaging guide (fields from `release.json`):

```bash
podman tag flagos-amd-qwen4-w8a8:candidate \
  harbor.baai.ac.cn/flagos-inner-models-release/flagrelease-qwen4-35b-a3b-w8a8-amd-tree_0.7.0_amd3.6-gems_e94848f530ba-vllm_0.32.0_flagos-plugin_5fd9a632065c-cx_0.14.1-python_3.12.13-torch_2.13.0_rocm7.2-pcp_rocm7.2.4-gpu_gfx1151-arc_amd64-driver_none:<UTC yyyymmddHHMM>
podman login harbor.baai.ac.cn
podman push --digestfile digest.txt <name:tag>     # record the manifest digest in the README
```

## 2. Run the same stack on the host (no container)

This is how the numbers of the optimization work were produced (mi395, Ubuntu 26.04, ROCm 7.2.3 user space, Python 3.12.12 venv
with torch `2.13.0+git733fca1`, vLLM `0.32.0+empty`, FlagTree `0.7.0+amd3.6`, the three repos installed editable at the commits above).

```bash
export VLLM_PLUGINS=fl USE_FLAGGEMS=1 GEMS_VENDOR=amd
export VLLM_FL_CONFIG=$PWD/context/amd-flaggems-only.yaml
export VLLM_FL_USE_FLAGGEMS_ATTN=1 VLLM_FL_STRICT=1
export VLLM_FL_FLAGOS_BLACKLIST=__no_blacklist__ VLLM_FL_GEMS_FORCE_OPS=add,cos
MODEL=/data/models/Qwen4-35B-A3B-W8A8

vllm serve $MODEL --served-model-name Qwen4-35B-A3B-W8A8 --host 0.0.0.0 --port 8000 \
  --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 32768 --max-num-seqs 8 \
  --no-enable-prefix-caching --engram-config '{"cpu_offload": false}' --limit-mm-per-prompt '{"image":4,"video":0}'
```

Offline (in-process) measurement used during optimization: `vllm.LLM(...)` with the same model, `max_num_seqs=8`,
`enable_prefix_caching=False`, `engram_config={"cpu_offload": False}`; prefill = median of 3 `generate(max_tokens=1)` calls,
decode = 64 `engine.step()` calls after all requests are decoding. Results on the host: prefill 4K/8K/16K 2355/2541/2561 tok/s,
decode bs1 23.45 ms, bs2 29.43 ms (1K context).

Optional, changes numerics (off by default): `VLLM_FL_LMHEAD_INT8=1` (int8 lm_head; decode bs1 21.6 ms; PPL 5.065 -> 5.082,
MATH-500 unchanged at 95.00).
