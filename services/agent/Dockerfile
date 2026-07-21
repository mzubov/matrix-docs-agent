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

# Cache external dependencies only; workspace members are built after their
# sources are copied (--no-install-workspace skips all workspace packages,
# including matrix-agent-api, whose src/ is not present in this layer yet).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package matrix-docs-agent

# Copy sources and install the project itself.
COPY packages/agent_api/ packages/agent_api/
COPY services/agent/ services/agent/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package matrix-docs-agent

EXPOSE 8000
CMD ["uvicorn", "matrix_docs_agent.main:app", "--host", "0.0.0.0", "--port", "8000"]
