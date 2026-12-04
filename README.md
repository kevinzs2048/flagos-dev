# flagos-dev

Development scripts, hardware verification suites, benchmarks, profiling tools, and reports across FlagOS backend targets.

## Subprojects

| Directory | Target / Scope | Companion Repo |
|---|---|---|
| [`hexagon/`](hexagon/README.md) | Qualcomm Hexagon v73/v81 (Snapdragon X2 Elite) verification, E2E benchmarks, microbenchmarks, Windows ARM64 FastRPC host/DSP shims, and reports | [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) (`hexagon-v81`) |
| [Qwen4-35B-A3B W4A16 on Iluvatar MR100](day0/Qwen4-moe/illuvatar/README.md) | Single-GPU vLLM deployment, Docker build, measurements and troubleshooting | [Pinned FlagOS forks](day0/Qwen4-moe/illuvatar/README.md#release-files-and-source-code) |
| [Qwen4-35B-A3B W8A8 on AMD Ryzen AI Max+ 395 (gfx1151)](day0/Qwen4-moe/amd/README.md) | Single-GPU vLLM + vllm-plugin-FL deployment, Harbor image on the FlagOS AMD base, build steps, measurements and troubleshooting | [kevinzs2048 forks, branch qwen4-moe-20261204](day0/Qwen4-moe/amd/README.md#release-files-and-source-code) |
