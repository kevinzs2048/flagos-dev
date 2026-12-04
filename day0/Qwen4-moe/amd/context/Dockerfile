# syntax=docker/dockerfile:1
# Variant B: FlagOS AMD base image (vLLM 0.32.0 / ROCm 7.2.4 / FlagTree 0.7.0+amd3.6) + the Qwen4 W8A8 adaptation
# commits of FlagGems / FlagGems-vllm / vllm-plugin-FL (branch qwen4-moe-20261204) installed over it.
ARG BASE
FROM ${BASE}
RUN --mount=type=bind,source=wheelhouse,target=/wheels,readonly \
    /flagos/bin/python -m pip install --no-cache-dir --no-deps --force-reinstall --no-index \
      /wheels/flag_gems-0.0.0-py3-none-any.whl /wheels/flaggems_vllm-0.1.0-py3-none-any.whl \
      /wheels/vllm_plugin_fl-0.0.0-py3-none-any.whl \
    && /flagos/bin/python -m pip freeze > /opt/flagos-pip-freeze.txt
COPY release.json amd-flaggems-only.yaml /opt/flagos/
COPY --chmod=755 serve-model smoke-test bench-serve /opt/flagos/bin/
ENV PATH=/opt/flagos/bin:/flagos/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VLLM_PLUGINS=fl USE_FLAGGEMS=1 GEMS_VENDOR=amd \
    VLLM_FL_CONFIG=/opt/flagos/amd-flaggems-only.yaml \
    VLLM_FL_USE_FLAGGEMS_ATTN=1 VLLM_FL_STRICT=1 \
    VLLM_FL_FLAGOS_BLACKLIST=__no_blacklist__ VLLM_FL_GEMS_FORCE_OPS=add,cos \
    PYTHONUNBUFFERED=1
ENTRYPOINT ["/opt/flagos/bin/serve-model"]
CMD []
