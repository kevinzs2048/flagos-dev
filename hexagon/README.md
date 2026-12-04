# Hexagon Backend Development (`flagos-dev/hexagon`)

Development tooling, compiler backends, hardware verification suites, benchmarks, Windows ARM64 FastRPC adapters, and reproducible environment setup guides for Qualcomm Hexagon NPU targets.

## Projects

| Directory | Description | Companion Repo |
|---|---|---|
| [`flagmega/`](flagmega/README.md) | **FlagMega on Hexagon v73/v81** (Snapdragon X2 Elite): from-zero setup guide ([`SETUP.md`](flagmega/SETUP.md)), 18/18 All-Op Golden suite, cross-engine `llama.cpp` CPU verification, E2E benchmarks (`1.7B` / `4B` / `35B`), microbenchmarks, Windows MCDM host/DSP shims (`build_win_host.ps1`), and reports | [`kevinzs2048/FlagMega`](https://github.com/kevinzs2048/FlagMega) (`hexagon-v81`) |
| [`commonir/`](commonir/README.md) | **FlagTree CommonIR (`FLIR tile.*`) → Hexagon C++17** pure-generative backend, patches, lit tests, runtime, and QCS8550 benchmarks | FlagTree CommonIR |

## Directory Layout

```text
hexagon/
├── README.md
├── flagmega/     # FlagMega Hexagon v73/v81 verification, benchmarks, Windows FastRPC shims, SETUP.md & reports
└── commonir/     # FlagTree CommonIR -> Hexagon C++17 backend, patches, tests & benchmarks
```
