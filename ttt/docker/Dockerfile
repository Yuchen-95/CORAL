# Build on top of a SLIME base image which already includes:
# SGLang, Megatron-LM, flash-attn, TransformerEngine, apex, DeepEP, Ray, uv, etc.
#
# Build from the CORAL repo root:
#   docker build -t coral-ttt -f ttt/docker/Dockerfile .
#
# Override the base image:
#   docker build --build-arg BASE_IMAGE=slimerl/slime:latest -t coral-ttt -f ttt/docker/Dockerfile .
#
# Run (requires --ulimit nofile for Ray):
#   docker run --gpus all --ipc=host --network host \
#     --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
#     -e CORAL_TASK_YAML=/app/examples/circle_packing/task.yaml \
#     -e HF_CKPT=/path/to/model \
#     coral-ttt:latest

ARG BASE_IMAGE=slimerl/slime:latest

FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV UV_BREAK_SYSTEM_PACKAGES=1

# =========================
# Install vanilla Megatron-LM
# =========================
ARG MEGATRON_COMMIT=3714d81d418c9f1bca4594fc35f9e8289f652862
RUN pip install pybind11 && \
    git clone https://github.com/NVIDIA/Megatron-LM.git /opt/megatron-lm && \
    cd /opt/megatron-lm && git checkout ${MEGATRON_COMMIT} && \
    pip install -e . --no-deps --no-build-isolation
ENV MEGATRON_ROOT=/opt/megatron-lm

# =========================
# Install Node.js and opencode (agent runtime)
# =========================
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
        | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_20.x nodistro main" \
        > /etc/apt/sources.list.d/nodesource.list \
    && apt-get update && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

RUN npm install -g opencode-ai@latest

# =========================
# Install SLIME and CORAL into system Python
# =========================
WORKDIR /app

COPY ttt/slime/ ttt/slime/
RUN cd ttt/slime && pip install -e . --no-deps --no-build-isolation

COPY pyproject.toml README* ./
COPY coral/ coral/
COPY ttt/ ttt/
# Install CORAL deps WITHOUT touching base-image packages (torch, transformers, sglang, torchvision).
# The base image has torch==2.9.1+cu129, transformers==4.57.1, sglang==0.5.9 — all compatible.
# Using --no-deps prevents pip from upgrading them via transitive dependencies.
# litellm[proxy] runtime deps are installed explicitly to avoid pulling torch/transformers.
RUN pip install hatchling hatch-vcs editables \
    && pip install -e . --no-deps --no-build-isolation \
    && pip install --no-deps accelerate peft httpx httpcore fastapi uvicorn starlette pylatexenc \
       litellm litellm-proxy-extras litellm-enterprise fastapi-sso \
    && pip install --no-deps gunicorn apscheduler croniter orjson jsonschema \
       jsonschema-specifications referencing rpds-py backoff email-validator \
       python-dotenv python-multipart sse-starlette rq redis mcp \
    && pip install fastuuid websockets tzlocal boto3 tiktoken \
    && pip uninstall -y torchao \
    && python3 -c "import torch; print('torch', torch.__version__); import transformers; print('tf', transformers.__version__); import sglang; print('sgl', sglang.__version__); from peft import get_peft_model; print('peft OK'); from litellm.proxy.proxy_server import app; print('litellm proxy OK')"

# =========================
# Entrypoint
# =========================
ENV CORAL_IN_DOCKER=1
# PYTHONPATH must be set globally so Ray workers inherit it
ENV PYTHONPATH="/app/ttt:/app/ttt/slime:/opt/megatron-lm"
COPY ttt/docker/entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh
ENTRYPOINT ["/docker-entrypoint.sh"]
