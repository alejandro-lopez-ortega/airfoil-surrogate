# syntax=docker/dockerfile:1
# The serving image: the package, the CPU build of torch, the five fold networks.
#
#   docker build -t airfoil-surrogate:m5w2 \
#       --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) \
#       --build-arg MODELS_MD5=$(grep -m1 md5 models.dvc | awk '{print $NF}') .
#   docker run --rm -p 8000:8000 airfoil-surrogate:m5w2
#   docker build --target test .          # the data-free tests, inside the build
#
# Three layers, slowest-changing first, so a code edit never re-downloads torch:
#   1. dependencies from the lock file     (changes when pyproject.toml / uv.lock change)
#   2. the package                         (changes when src/ changes)
#   3. the models                          (changes when models/ changes)

FROM python:3.14-slim AS base
# uv, pinned to the version that wrote uv.lock on the dev machine (uv --version, 2 Nov)
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /bin/
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# 1. Dependencies only: [project] plus the cpu torch group. No default groups,
#    so no dev, no cu130, no train (decision 3). The bind mounts let uv read the
#    two files without copying them into the layer; the cache mount keeps the
#    downloaded wheels between builds.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-default-groups --group cpu

# 2. The package, installed into the same environment.
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group cpu
ENV PATH="/app/.venv/bin:$PATH"


# --- the tests, run while building:  docker build --target test . --------------
# Fails the build if a data-free test fails. Needs the dev and train groups and
# the scripts, because the suite covers the scripts too; none of that reaches
# the runtime stage below.
FROM base AS test
# LightGBM's wheel needs the system's OpenMP runtime, which the slim base lacks.
# Only this stage needs it: the runtime image has no LightGBM (decision 3).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group cpu --group dev --group train
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
RUN pytest -m "not data"          # pyproject's addopts already has -q


# --- the image that runs ------------------------------------------------------
FROM base AS runtime
ARG GIT_COMMIT=unknown
ARG MODELS_MD5=unknown
LABEL org.opencontainers.image.source="https://github.com/alejandro-lopez-ortega/airfoil-surrogate" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      airfoil.models.md5="${MODELS_MD5}"

# 3. The served model: the five fold networks, from a local `dvc pull` (decision 2).
COPY models/mlp_tuned_v2/ models/mlp_tuned_v2/
ENV AIRFOIL_MODEL_DIR=/app/models/mlp_tuned_v2

EXPOSE 8000
CMD ["uvicorn", "airfoil_surrogate.api:app", "--host", "0.0.0.0", "--port", "8000"]
