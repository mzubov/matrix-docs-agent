# syntax=docker/dockerfile:1
# Build context is the repository root (uv workspace).
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

# Copy workspace manifests first for better layer caching.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/agent_api/pyproject.toml packages/agent_api/
COPY services/agent/pyproject.toml services/agent/
COPY services/streamlit/pyproject.toml services/streamlit/

# Sync only the UI package (and its workspace deps).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --package matrix-docs-ui

# Copy sources and install the project itself.
COPY packages/agent_api/ packages/agent_api/
COPY services/streamlit/ services/streamlit/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package matrix-docs-ui

EXPOSE 8501
CMD ["streamlit", "run", "services/streamlit/src/matrix_docs_ui/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501"]
