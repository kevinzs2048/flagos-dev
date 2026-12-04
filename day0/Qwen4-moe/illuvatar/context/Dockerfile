ARG BASE
FROM ${BASE}
COPY image-entrypoint /opt/flagos/bin/image-entrypoint
COPY modelscope-9903519-config.json /opt/flagos/compat/
COPY README.md /opt/flagos/README.md
COPY build-and-validation.tar.gz /opt/flagos/support/build-and-validation.tar.gz
RUN chmod 755 /opt/flagos/bin/image-entrypoint && bash -n /opt/flagos/bin/image-entrypoint
ENTRYPOINT ["/opt/flagos/bin/image-entrypoint"]
CMD []
