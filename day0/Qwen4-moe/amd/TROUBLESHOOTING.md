# Troubleshooting

Problems met while packaging and serving Qwen4-35B-A3B W8A8 on the Ryzen AI Max+ 395 (2026-12-04), with what fixed them.

## 1. Use the FlagOS AMD base image; a from-scratch image needed many extra fixes

A first image was assembled from `ubuntu:26.04` plus the host's ROCm 7.2.3 tree, Python 3.12.12 and venv. It worked after fixes,
but was 19.6 GB, slow to build (14 GB ROCm layer) and diverged from the FlagOS base. The released image instead starts from
`harbor.baai.ac.cn/flagos-app/vllm0.32.0-amd-rocm7.2.4:...` (gfx1151 in torch's arch list, same FlagTree 0.7.0+amd3.6) and only
replaces FlagGems / FlagGems-vllm / vllm-plugin-FL. Measured performance is the same as the from-scratch image within noise.
Fixes the from-scratch image needed (useful if you ever build one):
- `libevent_core-2.1.so.7` missing at `import torch` (Open MPI dependency); an `ldd` scan of all `.so` files also found
  `libdw`, `libatomic`, `libtirpc`, `libnsl`, `libjpeg8`, `libgdbm_compat`.
- `RuntimeError: Failed to find C compiler` at engine start: Triton builds its kernel-launcher stub with the system C compiler at
  run time, so the image needs `gcc` and `libc6-dev`.

## 2. First start takes ~14 minutes

Measured 850 s to `Application startup complete` with an empty cache. Triton compiles every kernel specialisation on first use,
serially, in the engine process: 1029 GPU binaries (`.hsaco`) and 186 launcher `.so` from ~135 kernels (autotuned kernels
dominate: e.g. GDN `chunk_fwd_kernel_o` 126 variants, `_dynamic_int8_quant_kernel_single_pass` 89), ~0.8 s each.
Mount `/root/.triton` and `/root/.cache` from the host; the next start took 280 s.

## 3. `Error parsing config for .../tokenizer-compat` in the startup log

Four such ERROR lines per start. vLLM probes the tokenizer directory for a model `config.json` and falls back; harmless.
`tokenizer-compat/` must still be present in the model directory.

## 4. `FlagTune Manifest has no package for platform 'amd-radeon-8060s'`

Printed by the base image's FlagTune at startup; it falls back to default configurations. The tile tables that matter for this
model live in the forks (e.g. the Radeon 8060S MoE table in FlagGems-vllm `fused_moe_config.yaml`). No action needed.

## 5. Serving TTFT is ~0.2 s higher than the offline numbers

Same host, same model, bs=1, 4K / 8K input:

| Measurement | 4K TTFT | 8K TTFT | TPOT |
|---|---:|---:|---:|
| offline `vllm.LLM` (in-process) | 1.75 s | 3.22 s | 23.47 ms |
| `vllm serve` on the host, idle machine | 1.92 s | 3.43 s | 23.5-23.6 ms |
| this image, first start | 1.99 s | 3.55 s | 23.55-23.63 ms |
| this image, warm compiler cache | 1.91 s | – | 23.57 ms |

The ~0.2 s step is HTTP + tokenisation + scheduling of `vllm serve`; compare serving numbers only with serving numbers.
The first container start is ~3% slower on prefill (kernels autotuned while the machine is busy compiling is the likely cause,
not verified); with a warm cache it matches the host. Decode is identical in all cases. Logs: [evidence/](evidence/).

## 6. Benchmark only on an idle, cooled machine

Prefill is compute-bound and the package runs at a 120 W cap; right after the 14-minute compile the clocks are lower. Wait for
GPU idle and ~60 s before `bench-serve` (the published table was measured that way).

## 7. The first bs=2 decode in a process is 25-45% slower

One-time effect (first two-request decode in a fresh process: 32-38 ms/step, then 26.1-26.2 ms on W4A16). Always run a warm-up
round per batch size before timing; `bench-serve` does.

## 8. `vllm bench serve`: `Only one platform plugin can be activated`

The benchmark client must not load the FL platform plugin: run it with `env -u VLLM_PLUGINS` (as `bench-serve` does).

## 9. Host-side pitfalls on the build machine

- Docker Hub and PyPI are only reachable through the local proxy: `podman pull/build` with `HTTPS_PROXY` / `--build-arg
  https_proxy=...` and `--network host`. Harbor (`harbor.baai.ac.cn`) is reachable directly.
- The dev environment script `env-723-fl.sh` exports `MODEL=test-qwen4` (the W4A16 checkpoint); export `MODEL` explicitly after
  sourcing it when serving W8A8.
- The host has Podman only; images built with Podman are standard OCI images (`docker pull` works on the Harbor copy).
- First push of an image on a different base uploads ~13 GB of layers; budget the time.
