# syntax=docker/dockerfile:1.7
ARG PYTHON_VERSION=3.12
ARG http_proxy
ARG https_proxy

# GPU build (default). For a CPU-only image (~GBs smaller):
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126

###############################################################################
# Stage 1 - builder: compilers + pip caches live here and never reach runtime
###############################################################################
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ENV http_proxy=${http_proxy}
ENV https_proxy=${https_proxy}


ARG TORCH_INDEX

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=100

# Only needed if some dependency has no wheel; try removing it once the build is green.
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# 1) torch first: huge, changes rarely -> its own cached layer.
COPY requirements-torch.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-torch.txt --index-url "${TORCH_INDEX}"

# 2) everything else (already-satisfied torch is left alone)
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Guards: fail the build if a dependency silently swapped torch for another build.
RUN pip check \
 && python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda)" \
 && if echo "${TORCH_INDEX}" | grep -q "/cu"; then \
        python -c "import torch; assert torch.version.cuda, 'CUDA torch was replaced by a CPU build'"; \
    fi

###############################################################################
# Stage 2 - runtime: slim python + venv. No CUDA toolkit needed: the PyTorch
# wheels bundle the CUDA libs; the host driver is injected by NVIDIA Container
# Toolkit when you run with --gpus.
###############################################################################
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
ARG UID=1000
ARG GID=1000
ARG LIONZ_MODELS=fdg

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0  \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --gid "${GID}" app \
 && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    LIONZ_TELEMETRY=0 \
    LIONZ_MODELS_DIRECTORY=/opt/models \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Bake model weights in (as root, read-only for the app user). By default lionz
# looks for them inside the venv, which the non-root user cannot write to.
RUN lionz -md "${LIONZ_MODELS}" \
 && chmod -R a=rX /opt/models

# Code is root-owned and read-only for the app user; byte-compile once now.
WORKDIR /app
COPY main.py .
COPY Modules/ Modules/
RUN python -m compileall -q /app

RUN mkdir -p /data/in /data/out && chown app:app /data/out
USER app

ENTRYPOINT ["python", "/app/main.py"]