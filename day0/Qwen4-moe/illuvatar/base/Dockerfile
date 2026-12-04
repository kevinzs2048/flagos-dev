ARG BASE=harbor.baai.ac.cn/flagrelease-public/vllm-plugin-fl@sha256:f8e039ab9ca33e6bbf51c7643bc21bdd89877b055d32d6a6e5d330d51ff9e82d
FROM ${BASE}
WORKDIR /opt/flagos
COPY wheelhouse /opt/flagos/wheelhouse
COPY runtime.lock release.json weights.sha256 iluvatar.yaml inventory.py base-pip-check.txt ./
RUN unset PIP_CONSTRAINT && python -m pip install --no-index --no-deps --force-reinstall --require-hashes --find-links=/opt/flagos/wheelhouse -r runtime.lock && (python -m pip check > image-pip-check.txt || test -s image-pip-check.txt)
COPY native /opt/flagos/native
COPY serve-model /opt/flagos/bin/serve-model
RUN chmod 755 /opt/flagos/bin/serve-model && bash -n /opt/flagos/bin/serve-model
ENV CUDA_VISIBLE_DEVICES=0 VLLM_PLUGINS=fl GEMS_VENDOR=iluvatar MODEL_PATH=/model LD_LIBRARY_PATH=/hostdrv:/usr/local/corex/lib64:/usr/local/openmpi/lib:/usr/local/lib HF_HUB_OFFLINE=1
EXPOSE 8000
ENTRYPOINT ["/opt/flagos/bin/serve-model"]
CMD []
