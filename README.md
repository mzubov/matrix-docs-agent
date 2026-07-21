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
| Generation | `qwen3:4b-instruct` (Q4) | ~2.5 GB |
| Embeddings | `embeddinggemma` | ~622 MB |

These are the exact tags the functional and performance evaluations are run against. `qwen3:4b-instruct` is a 4B **non-thinking** instruct model, chosen so answers stay interactive on a CPU laptop (developed/tested on a 12th-gen Core i7 / 32 GB RAM): the thinking-enabled `qwen3:4b` generates a large hidden chain-of-thought before the first visible token, which pushes a one-sentence answer to ~100 s on CPU, whereas the instruct variant answers the same question in ~20 s. Generated tokens are capped (`GENERATION_NUM_PREDICT=512`) and the model is kept resident between requests (`OLLAMA_KEEP_ALIVE=30m`). Ollama is run with an 8K context and single-request concurrency (`OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_NUM_PARALLEL=1`) to keep latency and memory in check. Under inference expect high CPU use, running fans, and a warm chassis.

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
