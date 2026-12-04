# MR100 W4A16 troubleshooting

These observations apply to the single-card release and the pinned ModelScope model in the [deployment guide](README.md).

## Startup fails with an EngramConfig error

The raw ModelScope configuration declares `Qwen4MoeForConditionalGeneration`. The image's vLLM build recognizes the older Qwen4 Exp identifiers for this model's n-gram embedding. Starting vLLM directly against the raw mount can fail during configuration validation with `EngramConfig requires a model with supported Engram embeddings and non-empty n-gram layer ids`.

Use the default container entry point, or invoke it in an already running container as shown in the guide. For the pinned input configuration, it checks the SHA-256, creates a temporary directory with links to the read-only model files, and supplies a compatibility configuration for vLLM. The configuration keeps the n-gram embedding in BF16. Check the PLE initialization log for `weight_dtype=torch.bfloat16, weight_device=cpu, pinned=True`. A different input configuration hash bypasses this mapping. [Entry point](context/image-entrypoint) · [Compatibility configuration](context/modelscope-9903519-config.json) · [Server settings](base/serve-model)

## Download fails or tensor comparisons disagree

Download on the host into a writable directory, then mount that directory read-only at `/model`. Pin revision `9903519c1d8305dc2da11a37fe84acc24ecb9b04`. To verify all 55 files, run the following on the Linux host from this guide's directory. [ModelScope download command](README.md#2-download-the-model-from-modelscope)

```bash
manifest="$PWD/evidence/modelscope/published.sha256"
(cd "$MODEL_DIR" && sha256sum -c "$manifest")
```

The earlier development checkpoint had 31 shards. The published checkpoint has 33. Of 94,166 tensors compared, 31,121 had identical bytes and 63,045 differed, including packed expert weights and scales. Compare outputs against a reference from the same checkpoint and request order. The three r2 streams matched 3,072 reference tokens under those conditions. MATH-500 and GPQA-Diamond accuracy remain unmeasured for this release. [Tensor comparison](evidence/modelscope/tensor-comparison.json) · [Release measurements](evidence/online-results.json)

## Reordering concurrent requests changes the generated tokens

On the earlier 31-shard development checkpoint, a two-request, 64-token probe matched both reference outputs for all 64 tokens in the original order. Reversing request arrival matched only the first two tokens of each stream. Both the development server and its packaged counterpart showed the same behavior. Keep request order fixed when reproducing the published token comparison. Order independence on the 33-shard release remains unverified. [Development server probe](evidence/development-order/original-order.txt) · [Packaged server probe](evidence/development-order/order-check.txt)

## The API takes several minutes to become ready

One fresh start took 464.7 seconds and a second fresh container using saved caches took 197.4 seconds. Model loading took about 135 seconds in both runs. Seed and mount the Triton and FlagGems cache directories when replacing containers. Each new vLLM process loads the model and captures CUDA Graphs. Wait for `Application startup complete` and check `/health`. With the two-step launch, start the server again after restarting the container that runs `sleep infinity`. [Cache setup and measurements](README.md#startup-time-and-persistent-compiler-caches)

## The card or driver is unavailable inside the container

The example selects physical card 6 on the host. Choose an available card and map that device and the three control devices shown in the deployment command. The server uses device index 0 inside this single-device container. The tested host used driver 5.0.0 and mounted its COREX driver libraries at `/hostdrv`. Retain the IPC and memlock settings for the pinned CPU embedding. [Docker invocation](README.md#3-start-the-container)

## Triton-only startup raises KeyError for MR8_ROOT

The published plugin can register native layout hooks during group-32 decode setup even when a Triton-only installation has no native directory. The r2 launcher enables native layouts and supplies `MR8_ROOT=/opt/flagos/native`. For a custom Triton-only build, use the reviewed plugin, which registers those hooks only when `MR_LAYOUT_COLD_GRAPH=1`. The regression test reproduced the failure on the release plugin and passed on the reviewed commit. [Source commits](README.md#release-files-and-source-code) · [Validation](evidence/review-validation.json)

## Batch 2 decode regresses after changing expert layout

In an earlier development experiment, applying the single-token storage layout across batches produced 1.099× baseline decode at B1 and 0.716× at B2, measured as geometric means over 4K, 8K, 16K and 32K input lengths. Keep the shipped batch-dependent layout and graph settings together. For the published checkpoint at 4K input and 1K output, B1 decode was 49.22 tok/s. B2 was 77.18 tok/s summed over the overlapping decode interval, or 65.67 output tok/s including time to first token. The r2 timing record covers 4K input. [Launcher settings](base/serve-model) · [Release measurements](evidence/online-results.json)

## Rebuilt native library has a different checksum

With the archived source and COREX toolchain, the review rebuild reproduced the shipped `libmr100.so` byte for byte. Four bytes in a kernel-argument name in the embedded ELF note differed in `libstream_lane.so`. In the candidate run, both rebuilt libraries and the reviewed plugin were mounted into r2. All 3,072 generated tokens matched r2 across B1 and B2. [Build instructions](BUILD.md) · [Rebuild and token comparison](evidence/review-validation.json)

## pip check reports dependency conflicts

The pinned base and the application wheel layer each reported ten dependency conflicts. For example, the plugin requested ModelScope 1.35.3 and the environment supplied 1.39.1. The packaging run retained the pinned environment for the recorded inference tests. Use the two reports when checking a local rebuild. [Base report](evidence/base-pip-check.txt) · [Application report](evidence/image-pip-check.txt)
