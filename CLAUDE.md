# CLAUDE.md

## About project

Agentic RAG assistant for Matrix protocol documentation is a chatbot that helps developers understand and use the Matrix protocol.
It answers questions using the official Matrix specification and related protocol documents, providing source-backed explanations instead of relying only on the model’s built-in knowledge.
The assistant is intended for developers building Matrix clients, bots, application services, homeserver integrations, or other protocol-compatible software.

## Stack

- Python 3.13 (pinned in `.python-version`)
- `uv` for dependencies, `pyproject.toml` manifest, commit `uv.lock`
- `LangGraph` for agentic workflow
- `Streamlit` for UI prototype
- `FastAPI` for UI to agent communication
- `httpx` for async HTTP calls
- `pydantic-settings` config, `structlog` logging, Ruff (format + lint), Pyright, pytest

## Layout

`uv` workspace `matrix-docs-agent-workspace` layout with 3 `services` and `src/` layout inside: 
- `matrix-docs-agent` - the agent service itself
- `matrix-docs-ui` - simple UI prototype with Streamlit
- `matrix-agent-api` - common shared models between UI and agent service

```
.
├── pyproject.toml
├── uv.lock
├── .python-version
├── compose.yaml
├── README.md
│
├── services/
│   ├── agent/
│   │   ├── pyproject.toml
│   │   ├── Dockerfile
│   │   ├── src/
│   │   │   └── matrix_docs_agent/
│   │   │       ├── __init__.py
│   │   │       ├── main.py
│   │   │       ├── config.py
│   │   │       ├── api/
│   │   │       ├── application/
│   │   │       ├── agent/
│   │   │       ├── rag/
│   │   │       └── infrastructure/
│   │   └── tests/
│   │       ├── unit/
│   │       └── integration/
│   │
│   └── streamlit/
│       ├── pyproject.toml
│       ├── Dockerfile
│       ├── src/
│       │   └── matrix_docs_ui/
│       │       ├── __init__.py
│       │       ├── app.py
│       │       ├── client.py
│       │       ├── event_renderer.py
│       │       └── config.py
│       └── tests/
│           ├── unit/
│           └── integration/
│
├── packages/
│   └── agent_api/
│       ├── pyproject.toml
│       ├── src/
│       │   └── matrix_agent_api/
│       │       ├── __init__.py
│       │       ├── requests.py
│       │       ├── events.py
│       │       ├── errors.py
│       │       └── client.py
│       └── tests/
│
├── data/
│   ├── sources.yaml            # ingestion manifest (build-side input)
│   └── questions.yaml          # golden set: router + retrieval ground truth (eval input)
│
├── evals/                      # offline evaluation harness (Python; `python -m evals`)
│
├── scripts/
│   ├── setup-models.sh
│   └── load_test.py
│
└── artifacts/
    ├── evaluation/             # `python -m evals` writes router/retrieval results here
    └── performance/
```

## Commands

Environment (installs all workspace members + the `ingest` and `notebooks` groups
via `default-groups`):

```bash
uv sync
```

Data ingestion — build the RAG corpus (needs Ollama running; see below):

```bash
uv run python -m ingestion fetch   # download the pinned rendered spec pages
uv run python -m ingestion build   # extract -> chunk -> index into ChromaDB
```

Prebuilt index — skip the slow embedding build / publish after a rebuild:

```bash
./scripts/download-index.sh   # fetch + verify + unpack the released index
./scripts/publish-index.sh    # maintainer: upload data/index as a GitHub Release asset
```

Notebooks — Jupytext-paired `.py:percent` sources under `notebooks/`:

```bash
uv run jupytext --sync notebooks/01_corpus_exploration.py   # regenerate the .ipynb
uv run jupyter lab                                          # edit/run notebooks
```

Services (Ollama + agent + UI). First-time — download the models into the volume:

```bash
cp .env.example .env
docker compose up -d ollama
./scripts/setup-models.sh   # pulls GENERATION_MODEL (granite3.1-moe:1b) + EMBEDDING_MODEL (embeddinggemma)
docker compose up -d
```

Normal startup (models persist in the `ollama-data` volume):

```bash
docker compose up -d
```

Quality gate — run before treating any change as complete:

```bash
uv run ruff check . --fix && uv run ruff format . && uv run pyright && uv run pytest
```

Evaluation — score the router node and retrieval subgraph against the golden set
(`data/questions.yaml`). Needs Ollama running + the built index; writes JSON to
`artifacts/evaluation/` and renders `docs/evaluation.md`:

```bash
uv run python -m evals retrieval   # retrieval metrics (embedding-bound; top_k/threshold sweep)
uv run python -m evals router      # router intent/hint accuracy across generation models
uv run python -m evals report      # render docs/evaluation.md from the JSON artifacts
uv run python -m evals all         # all of the above
```

## Architecture (non-obvious rules)

- The agent must be channel-agnostic, Streamlit UI prototype is the first UI, later Matrix will be added.
- Never log or commit secrets, tokens, or full private user messages. Structured log fields over interpolated strings, e.g. `log.info("message_processed", user_id=user_id, tool_calls=count)`.

## Testing

- **Tests are mandatory for every change.** All new or changed code ships with tests in the same PR — a patch without tests is not done. Test-first is the default working style: write the test before or alongside the code when the contract is clear; relax the ordering (never the requirement) only for trivial wiring or exploratory spikes.
- Coverage target is **90%**. The enforcing `--cov-fail-under=90` gate is adopted but switched on only once the existing skeleton is backfilled to threshold; until then the 90% bar applies to all new code by policy.
- pytest only. Fast deterministic tests in `tests/unit/`, boundary tests in `tests/integration/`.
- Mock external APIs and LLM calls by default; real calls only in explicit integration/eval tests.
- Evals start as deterministic pytest regression checks (tool-call correctness, intent, schema validity, refusal behavior). No LLM-as-judge initially.
- pytest runs with `asyncio_mode=auto` (no `@pytest.mark.asyncio` needed) and `--strict-markers --strict-config` + coverage (`--cov=matrix-docs-agent`) via `addopts` in `pyproject.toml` — unknown markers and config keys fail the run.

## Git workflow

- Branch off `dev` for every feature or fix: `git checkout -b <type>/<short-description>` (e.g. `feat/add-expiry-check`, `fix/db-connection-leak`).
- Never commit directly to `main` or `dev`.
- After the quality gate passes, push the branch and open a PR targeting `dev`.
- Merge into `dev` via PR (squash or merge commit — keep history readable). `main` is reserved for releases.
- Delete the branch after merge.

## When changing code

Understand existing structure first. Prefer small patches over rewrites; keep public interfaces stable unless intentionally changing them. Update tests with behavior changes. Don't add dependencies, new architectural patterns, or product behavior without a clear reason. Leave no dead code or unused imports.
