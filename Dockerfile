# syntax=docker/dockerfile:1
# Base images are pinned by digest; Dependabot (docker ecosystem) keeps them current.

FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS build
COPY --from=ghcr.io/astral-sh/uv@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY app ./app
# The weights travel inside the image (specs/LAB-38, research R4): the pinned revision of the model that Settings names,
# only the files the service reads. At run time nothing is downloaded and no other model can be loaded.
ENV HF_HOME=/opt/hf PATH="/app/.venv/bin:${PATH}" PYTHONPATH=/app
RUN python - <<'PY'
from huggingface_hub import snapshot_download

from app.core.config import Settings

settings = Settings()
snapshot_download(
    settings.model_name,
    revision=settings.model_revision,
    allow_patterns=[
        "config.json",
        "model.safetensors",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ],
)
PY

FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1
# CVE-2026-109518 (HIGH, remote code execution via hard link reuse in apt) is fixed in apt and libapt-pkg7.0 3.0.4,
# and CVE-2026-76844 and CVE-2026-85091 (HIGH, zlib) in zlib1g 1:1.3.dfsg+really1.3.1-1+deb13u1, but none is in the
# pinned base digest yet; remove this upgrade once a Dependabot bump of the base image includes the fixes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends --only-upgrade apt libapt-pkg7.0 zlib1g \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid 10001 --no-create-home app
WORKDIR /app
COPY --from=build --chown=10001:10001 /app /app
COPY --from=build --chown=10001:10001 /opt/hf /opt/hf

USER 10001
EXPOSE 8000
# One worker on purpose: each process holds its own copy of the model (about 0.5 GB).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
