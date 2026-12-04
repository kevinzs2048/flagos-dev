# Source and build inputs for MR100 r2

The published image configuration is recorded in [the Harbor manifest record](evidence/harbor-published.json). The component Git trees, parents and exact wheel hashes are in [base/release.json](base/release.json). The three component snapshots belong to the Git branch `release/mr100-w4a16-r2` in their respective repositories. The source bundles in the image contain the same commits under `mr100-w4a16-delivery`.

The upstream URLs in the original manifests identify the parent projects. Fetch the MR100 commits from the forks in the [source table](#component-source-revisions). The image also includes the native binaries and the pinned wheel archive needed for an offline build.

The r2 build adds the default entry point, ModelScope compatibility configuration and developer materials to the application image. [context/README.md](context/README.md) supplies the quick-start for new builds. The [original r2 quick-start](https://github.com/kevinzs2048/flagos-dev/blob/2134d6839bcfb7ef18d10761f6653df25a5e2af3/day0/Qwen4-moe/illuvatar/context/README.md) records the text embedded in the published image. [README.md](README.md) is the current deployment guide.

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

## Component source revisions

The three operator and integration packages in the Harbor image come from the following commits on `release/mr100-w4a16-r2` in the **kevinzs2048 forks**. The table links to the source used to build each wheel. The build manifest also records the corresponding tree and wheel hashes. [Wheel manifest](base/release.json)

| Component | Commit in Harbor r2 | Where to inspect the changes |
|---|---|---|
| FlagGems | [`27dc16d8`](https://github.com/kevinzs2048/FlagGems/commit/27dc16d89b79fc587ee355e29802bb684cef5014) | [MR100 projection and TLE operators](https://github.com/kevinzs2048/FlagGems/tree/27dc16d89b79fc587ee355e29802bb684cef5014/src/flag_gems/runtime/backend/_iluvatar/ops), [W4A16 expert layout](https://github.com/kevinzs2048/FlagGems/blob/27dc16d89b79fc587ee355e29802bb684cef5014/src/flag_gems/runtime/backend/_iluvatar/ops/qwen4_expert_layout.py) |
| FlagGems-vllm | [`5cb76c67`](https://github.com/kevinzs2048/FlagGems-vllm/commit/5cb76c67344b075b5dab90398e4aaeafcf201f56) | [Iluvatar QSA union](https://github.com/kevinzs2048/FlagGems-vllm/blob/5cb76c67344b075b5dab90398e4aaeafcf201f56/src/flaggems_vllm/ops/qwen4/qsa_union_iluvatar.py), [sparse paged attention](https://github.com/kevinzs2048/FlagGems-vllm/blob/5cb76c67344b075b5dab90398e4aaeafcf201f56/src/flaggems_vllm/ops/qwen4/qsa_sparse_paged_attention.py) |
| vllm-plugin-FL | [`11e49096`](https://github.com/kevinzs2048/vllm-plugin-FL/commit/11e490963dd8741b8e54a931990a90702cbbcd7a) | [W4A16 group-32 decode dispatch](https://github.com/kevinzs2048/vllm-plugin-FL/blob/11e490963dd8741b8e54a931990a90702cbbcd7a/vllm_fl/patches/qwen4_g32_decode.py), [expert layout and CUDA Graph selection](https://github.com/kevinzs2048/vllm-plugin-FL/blob/11e490963dd8741b8e54a931990a90702cbbcd7a/vllm_fl/patches/qwen4_expert_layout.py) |

**Post-release review.** The plugin's `review/mr100-w4a16-r2` branch preserves the COREX C++/CUDA sources and build script for the two expert libraries already shipped as binaries. A second commit fixes startup in a Triton-only configuration. The Harbor image uses the plugin commit in the table. [Native source and build script](https://github.com/kevinzs2048/vllm-plugin-FL/tree/786a4c11f0674ca7dd6655ee25860404e1c84b08/csrc/iluvatar/qwen4_w4a16) · [Triton-only fix and regression test](https://github.com/kevinzs2048/vllm-plugin-FL/commit/87b47b057b2026527d2db0874da426893de35dfc) · [Candidate validation](evidence/review-validation.json)

The deployment recipe was archived in the private auto-day0 fork. All files needed to follow the deployment guide are available here. [auto-day0 provenance, collaborator access required](https://github.com/kevinzs2048/auto-day0/commit/9c294566e1c1f1252a8a7fa90202c3bcb4a42fab)
