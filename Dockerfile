# syntax=docker/dockerfile:1
FROM python:3.11-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

# Service without models. Mount them at /models.
FROM python:3.11-slim-trixie AS service
# pip is not needed at runtime and brings its own security updates.
RUN pip uninstall --yes --root-user-action=ignore setuptools wheel pip && useradd --uid 10001 --no-create-home app
COPY --from=builder /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 \
    DEFECT_MODELS_DIR=/models ORT_DISABLE_TELEMETRY=1
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s CMD \
    ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health/ready', timeout=2)"]
CMD ["python", "-m", "mvtec_defect.serving"]

# Service with models inside, for Kubernetes: one image tag is one exact release.
FROM service AS release
COPY models /models
