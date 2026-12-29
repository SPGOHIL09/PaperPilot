# syntax=docker/dockerfile:1.7
# PaperPilot serving API (Part 7): CPU-only, non-root, no data/models/secrets inside.
# Models, the BM25 index and the paper catalog come from the private bundle mounted at /bundle;
# the vectors live in a Qdrant server (compose.yaml). Build from the repo root:
#   docker build -f docker/api.Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) \
#     -t paperpilot-api:dev .
# The release manifest (Part 8) is copied to /app/configs/release.json, where the default
# `release_file` (relative to WORKDIR /app) finds it; a bundle's /bundle/release.json still takes
# precedence (serving.loader.release_path).
ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm

FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

# ---------- builder: a pruned, CPU-only virtualenv in /opt/venv ----------
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
# Pinned requirements from uv.lock. --prune drops a package and the dependencies only it needs:
# mlflow (experiment tracking), datasets/accelerate (sentence-transformers[train]) and the
# ingest-only parsers are never imported by the API. torch is installed separately below as the
# CPU wheel of the locked version, so its CUDA requirements (nvidia-*, cuda-*, triton) are dropped.
RUN uv export --locked --no-dev --extra ml --no-emit-project --no-hashes --no-header \
        --no-annotate \
        --prune mlflow --prune datasets --prune accelerate \
        --prune arxiv --prune pymupdf4llm --prune beautifulsoup4 --prune lxml \
        > requirements-locked.txt \
    && sed -n 's/^torch==\([^ ;]*\).*/\1/p' requirements-locked.txt > torch-version \
    && test -s torch-version \
    && grep -v -E '^(torch|triton|nvidia-|cuda-)' requirements-locked.txt > requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-deps -r requirements.txt \
    && uv pip install --python /opt/venv/bin/python --no-deps \
        --index-url https://download.pytorch.org/whl/cpu "torch==$(cat torch-version)" \
    && rm -rf /opt/venv/lib/python3.12/site-packages/torch/test \
        /opt/venv/lib/python3.12/site-packages/torch/include
# (torch/test: C++ test binaries; torch/include: headers for compiling extensions. ~180 MB.)
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python --no-deps .

# ---------- runtime ----------
FROM ${PYTHON_IMAGE} AS runtime
ARG GIT_COMMIT=unknown
ARG IMAGE_SOURCE=https://github.com/SPGOHIL09/PaperPilot
LABEL org.opencontainers.image.title="paperpilot-api" \
      org.opencontainers.image.description="PaperPilot RAG API (CPU)" \
      org.opencontainers.image.source="${IMAGE_SOURCE}" \
      org.opencontainers.image.revision="${GIT_COMMIT}"

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --home-dir /app --no-create-home \
        --shell /usr/sbin/nologin app \
    && mkdir -p /app /bundle /logs \
    && chown app:app /app /logs

COPY --from=builder /opt/venv /opt/venv

# Settings fields (paperpilot.config.Settings, prefix PAPERPILOT_) point into the bundle.
ENV PATH=/opt/venv/bin:$PATH \
    GIT_COMMIT=${GIT_COMMIT} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PAPERPILOT_SERVE_HOST=0.0.0.0 \
    PAPERPILOT_SERVE_PORT=8000 \
    PAPERPILOT_DEVICE=cpu \
    PAPERPILOT_MODELS_DIR=/bundle/models \
    PAPERPILOT_DATA_DIR=/bundle/data \
    PAPERPILOT_SERVE_LOG_DIR=/logs \
    HF_HOME=/bundle/hf \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True

# Build-time assertions: the serving stack imports, torch is the CPU build, nothing pruned is back.
RUN python - <<'EOF'
import importlib, pathlib, sysconfig
for name in ("paperpilot.serving.app", "fastapi", "uvicorn", "sentence_transformers"):
    importlib.import_module(name)
import torch
assert torch.version.cuda is None, f"CUDA torch in the image: {torch.version.cuda}"
site = pathlib.Path(sysconfig.get_paths()["purelib"])
banned = ("nvidia", "triton", "mlflow", "cuda")
found = sorted(p.name for p in site.iterdir() if p.name.lower().startswith(banned))
assert not found, f"pruned packages are installed: {found}"
print("ok: torch", torch.__version__)
EOF

# The release manifest, after the heavy layers so a promotion only rebuilds the last few layers.
# Root-owned, read-only for the app user; the build fails unless it parses as release-v1.
COPY configs/release.json /app/configs/release.json
RUN python - <<'EOF'
from pathlib import Path
from paperpilot.release.schema import load_release_file
rf = load_release_file(Path("/app/configs/release.json"))
print("ok: release", rf.production)
EOF

USER app
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PAPERPILOT_SERVE_PORT', '8000'), timeout=4)"]
CMD ["paperpilot", "serve", "api"]
