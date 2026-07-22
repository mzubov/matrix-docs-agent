# Matrix docs agent

## Project Description

Agentic RAG assistant for Matrix protocol documentation is a chatbot that helps developers understand and use the Matrix protocol. 
It answers questions using the official Matrix specification and related protocol documents, providing source-backed explanations instead of relying only on the model’s built-in knowledge.

The assistant is intended for developers building Matrix clients, bots, application services, homeserver integrations, or other protocol-compatible software.

## Problem

The Matrix protocol is extensive, versioned, and distributed across multiple specification areas. Developers often need to determine:

- which part of the specification applies to a particular use case;
- what an event type, endpoint, error code, or field means;
- how protocol behaviour differs between versions;
- whether a feature is part of the stable specification or only described in a proposal;
- whether a supplied Matrix artefact is consistent with the documented protocol.

Finding this information manually can require searching across several documents, understanding exact protocol terminology, and combining multiple related sections.

## Objectives

The project aims to:

- provide clear answers grounded in official Matrix documentation;
- help developers find relevant protocol sections more quickly;
- explain protocol concepts in the context of a concrete question or artefact;
- distinguish stable behaviour from version-specific or proposed behaviour;
- preserve source references so users can verify the answer;
- identify when the available documentation is insufficient for a reliable conclusion.

## Why This Problem Is Relevant

Matrix is an open and extensible communication protocol used by clients, bots, integrations, and federated services. Its flexibility also creates a significant learning and navigation burden for developers.

General-purpose language models may know common Matrix concepts, but their internal knowledge can be incomplete, outdated, or inaccurate for exact protocol versions, identifiers, and proposal statuses. Protocol development requires authoritative and traceable answers rather than plausible recollection.

## User Needs

The assistant addresses the needs of developers who want to:

- understand unfamiliar Matrix concepts and terminology;
- locate the correct specification section;
- investigate unexpected protocol behaviour;
- analyse Matrix events, requests, responses, and identifiers;
- compare behaviour across protocol or room versions;
- verify whether a feature is stable, proposed, deprecated, or unsupported.

## Why Agentic RAG Is Advantageous

A single user request may contain several independent questions, protocol identifiers, structured artefacts, and version-specific constraints. Answering it reliably may require analysing the supplied information, searching different parts of the documentation, and combining several pieces of evidence.

Retrieval-Augmented Generation allows the assistant to ground its answers in a controlled and current documentation corpus. The agentic approach allows it to adapt the investigation to each request, separate complex questions into smaller parts, select the relevant sources, and report uncertainty when the available evidence is insufficient.

This makes the assistant more reliable, traceable, and useful than a general chatbot answering from model memory alone.

## Data Pipeline

The retrieval corpus is built offline from the **pinned Matrix Specification `v1.19`**. Rather than crawling, an explicit manifest (`data/sources.yaml`) lists the rendered specification pages to ingest, grouped into three corpora — `core` (API families + appendices), `room_versions` (per-room-version rules), and `cryptography` (Olm/Megolm). The pipeline fetches those pages, extracts the main article content, chunks it heading-aware, and indexes the chunks into a persistent **ChromaDB** store.

### Getting the index

**Fast path (recommended)** — download the prebuilt index from the project's GitHub Release (verified by checksum, unpacked into `data/index/`):

```bash
./scripts/download-index.sh
```

**Reproducible path** — rebuild it from scratch (requires Ollama with the embedding model pulled; embedding the corpus on a CPU takes on the order of an hour per large page):

```bash
uv run python -m ingestion fetch   # download the rendered spec pages -> data/raw/
uv run python -m ingestion build   # extract -> chunk -> index -> data/index/ (Chroma)
```

The index artifact is named `matrix-spec-<version>-<embedding model>.tar.gz` because an index is only valid with the exact embedding model that built it — the same model must embed queries at retrieval time, so `./scripts/setup-models.sh` is required either way.

Maintainer note: after rebuilding the index, republish it with `./scripts/publish-index.sh` (needs an authenticated `gh` CLI).

`notebooks/` holds Jupytext-paired exploration/evaluation notebooks that **import** the pipeline code rather than reimplementing it.

### Models (Ollama)

No paid APIs are used. An **Ollama** container serves both models over HTTP (called via LangChain):

| Role | Model | Approx. download |
| --- | --- | --- |
| Generation | `granite3.3:2b` | ~1.5 GB |
| Embeddings | `embeddinggemma` | ~622 MB |

The generation model drives both the router node and answer synthesis. `granite3.3:2b` is the default because it was the best **router quality/latency trade-off** in the evaluation (100% intent accuracy, warm p50 5.5s) — see [docs/evaluation.md](docs/evaluation.md). The earlier default `granite3.1-moe:1b` was chosen on raw synthesis speed alone ([docs/model-benchmark.md](docs/model-benchmark.md)) but routes poorly (65% intent); it remains the fastest **synthesizer** on CPU (MoE, ~400M active params), and `granite3.3:2b`'s synthesis TTFT was not benchmarked, so switch back via `GENERATION_MODEL` if answer latency matters more than routing quality. Generated tokens are capped (`GENERATION_NUM_PREDICT=512`) and the model is kept resident (`OLLAMA_KEEP_ALIVE=30m`); Ollama runs with an 8K context and single-request concurrency (`OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_NUM_PARALLEL=1`).

**First-time setup** (needs internet; weights download into the persistent `ollama-data` volume):

```bash
cp .env.example .env
docker compose up -d ollama
./scripts/setup-models.sh    # pulls GENERATION_MODEL + EMBEDDING_MODEL
docker compose up -d
```

**Normal startup** (models already persisted in the volume):

```bash
docker compose up -d
```

Verify the models are present:

```bash
docker compose exec ollama ollama ls
```

> `docker compose down` keeps the models; `docker compose down -v` **deletes** the `ollama-data` volume and forces a re-download.

> The ingestion, parsing, and notebook dependencies live in the root `ingest`/`notebooks` dependency groups and are deliberately **kept out of the agent and UI service images** — those containers only ever receive their own package's dependencies.

## Evaluation

Two agent components are scored against a golden set (`data/questions.yaml`, 20 cases) by
the deterministic offline harness in `evals/` (`uv run python -m evals {retrieval,router,report}`).
Full results, methodology, and per-model tables are in **[docs/evaluation.md](docs/evaluation.md)**.

- **Router node** (intent + hint classification, swept across 10 generation models; warm CPU
  latency measured with a discarded warm-up + repeated runs, cold-start reported separately):
  highest measured quality is `qwen3:4b-instruct` (**100% intent**, 45% exact, warm p50 8.2s);
  the best quality/latency trade-off is `granite3.3:2b` (also **100% intent**, warm p50 5.5s),
  while the previous speed-chosen default `granite3.1-moe:1b` scores only **65% intent** despite
  the fastest p50 (0.9s). Every model returned valid structured output. This surfaced the
  **quality-vs-latency trade-off** the speed-only benchmark could not — and motivated switching
  the default to `granite3.3:2b` — while showing cold-start (12–76s) dominates first-call latency
  on CPU.
- **Retrieval subgraph** (embedding-bound; `top_k`/threshold/hints sweep over the 11 retrieval
  cases): **hit@k = 100%** and recall ≈ 0.92 at the calibrated 0.3 threshold. Recall is flat from
  k=3 to k=10 (the gold section is in the top few hits), correct golden hints add ~9 points of
  recall, and raising the threshold to 0.4–0.5 sharply drops real evidence — confirming the 0.3
  calibration. The runtime grader marks all 11 cases `strong`, but golden-set scoring exposes
  incomplete evidence in four (matrix-004/006/007/011): the score-based grader detects empty
  retrieval, not semantic completeness.
