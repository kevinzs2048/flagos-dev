# Source and build inputs for MR100 r2

The published image configuration is recorded in [the Harbor manifest record](evidence/harbor-published.json). The component Git trees, parents and exact wheel hashes are in [base/release.json](base/release.json). The three component snapshots belong to the Git branch `release/mr100-w4a16-r2` in their respective repositories. The source bundles in the image contain the same commits under `mr100-w4a16-delivery`.

The upstream URLs in the original manifests identify the parent projects. Fetch the MR100 commits from the forks in the [source table](README.md#release-files-and-source-code). The image also includes the native binaries and the pinned wheel archive needed for an offline build.

The r2 build adds the default entry point, ModelScope compatibility configuration and developer materials to the application image. [context/README.md](context/README.md) preserves the quick-start embedded in the published image. [README.md](README.md) is the current deployment guide.

## Build from the release inputs

Run these commands in this directory on the MR100 Docker host. Set `IMAGE_REF` to the published image as shown in the deployment guide, and load or pull the pinned base image before building. The developer archive is available inside that image or from the release directory on the build host.

```bash
set -eu
container=$(docker create "$IMAGE_REF")
docker cp "$container:/opt/flagos/support/build-and-validation.tar.gz" context/
docker rm "$container" >/dev/null
project_dir=$PWD
(cd context && sha256sum -c "$project_dir/base/build-and-validation.tar.gz.sha256")

inputs=$(mktemp -d)
tar -xzf context/build-and-validation.tar.gz -C "$inputs"
DOCKER_BUILDKIT=0 docker build --network=none \
  -f base/Dockerfile -t qwen4-mr100-base:local "$inputs/context"
DOCKER_BUILDKIT=0 docker build --network=none \
  --build-arg BASE=qwen4-mr100-base:local -t qwen4-mr100-r2:local context
```

The first build requires the pinned COREX/vLLM base image in the local Docker cache. The archive supplies the version-locked wheels and two compiled expert libraries. The component repositories retain their operator implementations. The native source and build script for `libmr100.so` and `libstream_lane.so` are in the vllm-plugin-FL review branch at `csrc/iluvatar/qwen4_w4a16/`, [commit `786a4c1`](https://github.com/kevinzs2048/vllm-plugin-FL/tree/786a4c11f0674ca7dd6655ee25860404e1c84b08/csrc/iluvatar/qwen4_w4a16). Compile there with `bash build.sh` under COREX 4.5.0. The published image continues to identify its original plugin wheel by commit `11e490963dd8741b8e54a931990a90702cbbcd7a`.

## Post-release source review

The plugin follow-up [`87b47b05`](https://github.com/kevinzs2048/vllm-plugin-FL/commit/87b47b057b2026527d2db0874da426893de35dfc) gates the native layout hooks on `MR_LAYOUT_COLD_GRAPH=1`. A regression test reproduced the Triton-only startup failure on the published plugin and passed on the follow-up. The MR100 B1/B2 runs used both rebuilt libraries, produced 3,072 matching output tokens and answered the Chinese arithmetic request. [Review measurements](evidence/review-validation.json)
