# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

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

`uv` workspace with three `src/`-layout members (each has its own `pyproject.toml`,
tests beside the code, and — for the two services — a `Dockerfile`):

- **`services/agent/`** → `matrix_docs_agent` — the FastAPI + LangGraph agent service.
  Internal packages: `api/` (routes, SSE), `application/` (chat service), `agent/`
  (parent graph), `rag/` (retrieval subgraph), `infrastructure/` (LLM, logging),
  plus `main.py` (app factory) and `config.py` (`AgentSettings`).
- **`services/streamlit/`** → `matrix_docs_ui` — the Streamlit UI prototype (first UI;
  agent is channel-agnostic).
- **`packages/agent_api/`** → `matrix_agent_api` — shared wire contract (requests,
  events, errors, client) imported by both sides.

Top-level packages (not workspace members; provisioned via dependency groups, kept out
of the service images) and their tests live at the repo root:

- **`ingestion/`** — build-time RAG corpus pipeline (`python -m ingestion`); tests in `tests/ingestion/`.
- **`evals/`** — offline evaluation harness (`python -m evals`); tests in `tests/evals/`.

Supporting dirs: `data/` (`sources.yaml` ingestion manifest, `questions.yaml` golden
set, `index/` = built Chroma index bind-mounted into the agent container), `notebooks/`
(Jupytext `.py:percent` sources), `docs/` (`evaluation.md`, `model-benchmark.md`,
rendered from artifacts), `scripts/`, `artifacts/`, `compose.yaml`.

## Commands

Environment (installs all workspace members + the `dev`, `ingest`, `evals`, and
`notebooks` groups via `default-groups`):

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
./scripts/setup-models.sh   # pulls GENERATION_MODEL (granite3.3:2b) + EMBEDDING_MODEL (embeddinggemma)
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

Single test — import mode is `importlib`, so file paths and nodeids work directly:

```bash
uv run pytest services/agent/tests/unit/test_graph.py::test_name   # one test
uv run pytest services/agent/tests/unit/test_graph.py -k pattern    # by pattern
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

### Agent graph (spread across multiple files — read together)

- **Parent graph** (`agent/graph.py`, `build_graph(model, rag_subgraph, checkpointer, *, relevance_threshold=0.3)`): 7 nodes — `route_request` (LLM → `RouteDecision`; also resets per-turn scratch at turn start), `clarify`, `decompose_request` (LLM → `TaskPlan`), `rag_worker` (fanned out per task via `Send`; invokes the injected RAG subgraph and filters candidates by `relevance_threshold`), `assess_evidence`, `synthesize_answer` (the **only** node that streams answer tokens), `verify_citations`. Conditional edges: `route_next` from `route_request` (→ `clarify` / skip retrieval straight to `synthesize_answer` for `conversation`/`out_of_scope` / else `decompose_request`) and `dispatch_tasks` from `decompose_request` (parallel `Send("rag_worker", …)` fan-out).
- **The RAG subgraph is injected, not a parent node** (`rag/subgraph.py`, `build_rag_subgraph`): `retrieve → grade`, with a conditional `should_retry` that does one bounded corrective pass — on retry it broadens (drops metadata filters, doubles `top_k`). It is built in the `main.py` lifespan and passed into `build_graph`, deliberately kept outside the parent node budget.
- **Per-turn scratch reducer** (`reset_add` in `graph.py`): `None` clears a channel, a list appends. `route_request` sends `None` to drop the previous turn's `evidence`/`retrieval_assessments`; parallel `rag_worker`s fan-in and accumulate. Conversation history persists via the SQLite checkpointer keyed by `thread_id = conversation_id` (`application/chat_service.py`), so per-turn evidence must **not** accumulate across turns — hence the reset.
- **Streaming seams** (`application/chat_service.py`): `graph.astream(stream_mode=["updates","messages","custom"])`. Only `AIMessageChunk`s tagged `langgraph_node="synthesize_answer"` become `TokenEvent`s; `custom` payloads map to Stage/Plan/Retrieval/CitationStatus events; `updates` captures the final answer. Errors after headers are sent become an in-band `ErrorEvent` — never a raised exception mid-stream.
- **Test injection seams** (`main.py` `create_app(settings, chat_model, checkpointer, retriever)`): the app factory accepts fakes. `Retriever` is a Protocol and grading is deterministic (no runtime LLM-as-judge). Unit tests use `StructuredFakeChatModel`/`FakeRetriever` from `services/agent/tests/conftest.py`; integration tests drive the real ASGI app over a dead Ollama port.
- **Query-side models are re-declared** in `rag/models.py` with **no import of `ingestion`** — the `Corpus`/`ApiFamily`/`SectionKind` literals there must stay in sync with `ingestion/models.py`, which is the source of truth.

## Testing

- **Tests are mandatory for every change.** All new or changed code ships with tests in the same PR — a patch without tests is not done. Test-first is the default working style: write the test before or alongside the code when the contract is clear; relax the ordering (never the requirement) only for trivial wiring or exploratory spikes.
- Coverage target is **90%**. The enforcing `--cov-fail-under=90` gate is adopted but switched on only once the existing skeleton is backfilled to threshold; until then the 90% bar applies to all new code by policy.
- pytest only. Fast deterministic tests in `tests/unit/`, boundary tests in `tests/integration/`.
- Mock external APIs and LLM calls by default; real calls only in explicit integration/eval tests.
- Evals start as deterministic pytest regression checks (tool-call correctness, intent, schema validity, refusal behavior). No LLM-as-judge initially.
- pytest runs with `asyncio_mode=auto` (no `@pytest.mark.asyncio` needed) and `--strict-markers --strict-config --import-mode=importlib` via `addopts` in the root `pyproject.toml` — unknown markers and config keys fail the run. `pytest-cov` is installed but `--cov` is not yet wired into `addopts`; measure coverage explicitly (e.g. `uv run pytest --cov`) until the `--cov-fail-under=90` gate above is switched on.

## Git workflow

- Branch off `dev` for every feature or fix: `git checkout -b <type>/<short-description>` (e.g. `feat/add-expiry-check`, `fix/db-connection-leak`).
- Never commit directly to `main` or `dev`.
- After the quality gate passes, push the branch and open a PR targeting `dev`.
- Merge into `dev` via PR (squash or merge commit — keep history readable). `main` is reserved for releases.
- Delete the branch after merge.

## When changing code

Understand existing structure first. Prefer small patches over rewrites; keep public interfaces stable unless intentionally changing them. Update tests with behavior changes. Don't add dependencies, new architectural patterns, or product behavior without a clear reason. Leave no dead code or unused imports.
