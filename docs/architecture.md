# Architecture

The system is a `uv` workspace with three members plus two build-time toolchains.
This document summarises how they fit together; for the full node-by-node contract,
read the source under `services/agent/src/matrix_docs_agent/`.

## Components

- **Agent service** (`services/agent/` → `matrix_docs_agent`) — a **FastAPI** app that
  streams answers over SSE and runs the **LangGraph** agent. Channel-agnostic by design.
- **UI** (`services/streamlit/` → `matrix_docs_ui`) — a **Streamlit** prototype that
  visualises the agent's stages, plan, retrieval, and streamed answer. First UI; Matrix
  as a channel can be added later.
- **Wire contract** (`packages/agent_api/` → `matrix_agent_api`) — shared request/event/
  error models and client imported by both sides.
- **Ollama** — serves the open-source generation and embedding models over HTTP.
- **ChromaDB index** — the persistent retrieval store, built offline (see
  [data-pipeline.md](data-pipeline.md)) and read by the agent at query time.

## Agent graph

The **parent graph** (`agent/graph.py`) has 7 nodes: `route_request` (LLM intent
routing + per-turn scratch reset), `clarify`, `decompose_request` (LLM task planning),
`rag_worker` (fanned out per task via `Send`), `assess_evidence`, `synthesize_answer`
(the only node that streams answer tokens), and `verify_citations`. Conditional edges
route conversation/out-of-scope requests straight to synthesis, ambiguous ones to
clarification, and the rest through decomposition and parallel retrieval.

The **RAG subgraph** (`rag/subgraph.py`) is a dedicated, modular `retrieve → grade`
pipeline with one bounded corrective retry (on retry it broadens: drops metadata
filters, doubles `top_k`). It is **injected** into the parent graph rather than being a
parent node, keeping retrieval cleanly separable.

## State and streaming

Per-turn scratch (evidence, assessments) uses a reset reducer so it does not accumulate
across turns, while conversation history persists via a **SQLite checkpointer** keyed by
`thread_id = conversation_id`. The agent streams `updates` / `messages` / `custom`
channels; only synthesis-node tokens become answer tokens, and errors after headers are
sent are surfaced in-band rather than raised mid-stream.

## Design notes

- The app factory (`main.py` `create_app`) accepts injected fakes (chat model,
  checkpointer, retriever) so the graph is testable without a live LLM. Grading is
  deterministic — no runtime LLM-as-judge.
- Query-side models (`rag/models.py`) are re-declared without importing `ingestion`;
  their corpus/family/section literals must stay in sync with `ingestion/models.py`,
  which is the source of truth.
