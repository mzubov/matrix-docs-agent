# Data pipeline and models

How the retrieval corpus is built and which local models power the agent. For the
quick-start run steps, see the [README](../README.md).

## Retrieval corpus

The retrieval corpus is built offline from the **pinned Matrix Specification `v1.19`**.
Rather than crawling, an explicit manifest (`data/sources.yaml`) lists the rendered
specification pages to ingest, grouped into three corpora — `core` (API families +
appendices), `room_versions` (per-room-version rules), and `cryptography` (Olm/Megolm).
The pipeline fetches those pages, extracts the main article content, chunks it
heading-aware, and indexes the chunks into a persistent **ChromaDB** store.

The source content is the **Matrix Specification** (© The Matrix.org Foundation),
published under the **Apache License 2.0** — a permissive license that allows
redistributing and building derivative works (such as our chunked, embedded index) with
attribution, and is compatible with this project's AGPL code.

`notebooks/` holds Jupytext-paired exploration/evaluation notebooks that **import** the
pipeline code rather than reimplementing it.

## Getting the index

**Fast path (recommended)** — download the prebuilt index from the project's GitHub
Release (verified by checksum, unpacked into `data/index/`):

```bash
./scripts/download-index.sh
```

**Reproducible path** — rebuild it from scratch (requires Ollama with the embedding
model pulled; embedding the corpus on a CPU takes on the order of an hour per large
page):

```bash
uv run python -m ingestion fetch   # download the rendered spec pages -> data/raw/
uv run python -m ingestion build   # extract -> chunk -> index -> data/index/ (Chroma)
```

The index artifact is named `matrix-spec-<version>-<embedding model>.tar.gz` because an
index is only valid with the exact embedding model that built it — the same model must
embed queries at retrieval time, so `./scripts/setup-models.sh` is required either way.

Maintainer note: after rebuilding the index, republish it with
`./scripts/publish-index.sh` (needs an authenticated `gh` CLI).

## Models (Ollama)

No paid APIs are used. An **Ollama** container serves both models over HTTP (called via
LangChain):

| Role | Model | Approx. download |
| --- | --- | --- |
| Generation | `granite3.3:2b` | ~1.5 GB |
| Embeddings | `embeddinggemma` | ~622 MB |

The generation model drives both the router node and answer synthesis. `granite3.3:2b`
is the default because it was the best **router quality/latency trade-off** in the
evaluation (100% intent accuracy, warm p50 5.5s) — see [evaluation.md](evaluation.md).
The earlier default `granite3.1-moe:1b` was chosen on raw synthesis speed alone
([model-benchmark.md](model-benchmark.md)) but routes poorly (65% intent); it remains
the fastest **synthesizer** on CPU (MoE, ~400M active params), and `granite3.3:2b`'s
synthesis TTFT was not benchmarked, so switch back via `GENERATION_MODEL` if answer
latency matters more than routing quality.

Generated tokens are capped (`GENERATION_NUM_PREDICT=512`) and the model is kept
resident (`OLLAMA_KEEP_ALIVE=30m`); Ollama runs with an 8K context and single-request
concurrency (`OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_NUM_PARALLEL=1`).

> The ingestion, parsing, and notebook dependencies live in the root `ingest`/`notebooks`
> dependency groups and are deliberately **kept out of the agent and UI service images** —
> those containers only ever receive their own package's dependencies.
