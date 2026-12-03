FROM lmsysorg/sglang@sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5
USER root
ENV PATH=/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/rsi-assets/huggingface \
    HF_HUB_CACHE=/opt/rsi-assets/huggingface/hub
# The Judge runs each server session as this user, so served code can read neither the Judge's files nor the clips.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin rsi-server
COPY source-manifest.json client-manifest.json assets.json prepare.py /opt/rsi-build/
RUN /opt/sglang/bin/python3 /opt/rsi-build/prepare.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH=/workspace/sglang/python
WORKDIR /workspace
ENTRYPOINT []
CMD ["/bin/bash"]
