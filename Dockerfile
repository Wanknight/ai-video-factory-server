FROM docker.io/library/asllm:2.2.1-pytorch2.13.0-ubuntu24.04-sail2.2.0-cuda13.0-sglang0.5.22-vllm0.27.0-py312

# Archive/dependency reference file (Option 2 bare-run via start_bare.sh is used on servers
# where buildkitd is inactive).
# Environment red line:
# NEVER install or upgrade torch, flash_attn, sglang, vllm, xformers,
# sageattention, or ltx-kernels in this image. Only add lightweight glue deps.

WORKDIR /bmcp/app

COPY requirements.txt /bmcp/app/requirements.txt
RUN pip install --no-cache-dir -r /bmcp/app/requirements.txt

COPY config /bmcp/app/config
COPY gateway /bmcp/app/gateway
COPY postproc /bmcp/app/postproc
COPY scripts /bmcp/app/scripts
COPY start_all.sh /bmcp/app/start_all.sh
COPY stop_all.sh /bmcp/app/stop_all.sh

RUN chmod +x /bmcp/app/start_all.sh /bmcp/app/stop_all.sh

ENV PYTHONUNBUFFERED=1 \
    VF_CONFIG_PATH=/bmcp/app/config/pool_config.yaml \
    VF_WORKSPACE_DIR=/bmcp/workspace \
    VF_MODELS_DIR=/bmcp/models \
    VF_HOST=0.0.0.0 \
    VF_PORT=8000 \
    REDIS_URL=redis://127.0.0.1:6379/0

EXPOSE 8000

CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
