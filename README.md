# flagos-dev

Development scripts, hardware verification suites, benchmarks, profiling tools, environment setup guides, and reports across FlagOS backend targets.

[Day 0 deployment README template](day0/README-template.md)

## Subprojects

| Directory | Target / Scope | Companion Repo |
|---|---|---|
| [`hexagon/`](hexagon/README.md) | Qualcomm Hexagon NPU targets: [`hexagon/flagmega/`](hexagon/flagmega/README.md) (FlagMega v73/v81 on Snapdragon X2 Elite, full setup/verification/benchmarks) and [`hexagon/commonir/`](hexagon/commonir/README.md) (FlagTree CommonIR -> Hexagon C++17 backend) | [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) (`hexagon-v81`) |
| [Qwen4-35B-A3B W4A16 on Iluvatar MR100](day0/Qwen4-moe/illuvatar/README.md) | Single-GPU vLLM deployment, Docker build, measurements and troubleshooting | [Pinned FlagOS forks](day0/Qwen4-moe/illuvatar/BUILD.md#component-source-revisions) |
| [Qwen4-35B-A3B W8A8 on AMD Ryzen AI Max+ 395 (gfx1151)](day0/Qwen4-moe/amd/README.md) | Single-GPU vLLM + vllm-plugin-FL deployment, Harbor image on the FlagOS AMD base, build steps, measurements and troubleshooting | [kevinzs2048 forks, branch qwen4-moe-20261204](day0/Qwen4-moe/amd/README.md#release-files-and-source-code) |
