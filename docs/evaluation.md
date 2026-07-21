# Agent evaluation: router node and retrieval subgraph

_Generated: 2026-07-21T21:38:45+00:00_

This report evaluates the two decision-making components of the agentic RAG workflow against the golden set:

- the **router node** — the LLM intent classifier that chooses the agent's path;
- the **retrieval subgraph** — the modular RAG retrieval over the Matrix spec index.

All scoring is deterministic: matched against golden ground truth, with no LLM-as-judge and no cloud evaluation service (per `CLAUDE.md`).

Golden set: `evals/questions.yaml` — 20 cases (11 retrieval-evaluated), spec `v1.19`.

## Key findings

- **Router — best model:** `qwen3:4b-instruct` at 100.0% intent accuracy (45.0% exact match), 11.28s mean latency.
- **Router — structured-output robustness:** every model returned parseable structured output on every case.
- **Retrieval — k plateaus early:** recall is identical at k=3 and k=10 (0.924), so the gold section is almost always in the top few hits — raising `top_k` adds noise, not coverage.
- **Retrieval — soft hints help:** the router's corpus/api-family hints lift recall from 0.833 to 0.924 (+0.091), which ties retrieval quality back to router accuracy.
- **Retrieval — threshold is sensitive:** recall falls to 0.318 at threshold 0.500; the calibrated 0.3 sits below that cliff, so raising it to be stricter would drop real evidence.

## Router node evaluation

Classified all **20** golden cases with each of **10** generation models. *Intent acc* is the primary metric (the routing decision that changes the agent's path); *exact match* additionally requires the clarification flag/question and both soft hints to match. *Valid output* is the share of cases where the model returned parseable structured output.

| Model | Intent acc | Exact match | Valid output | Corpus hint | API hint | Clarify | Mean latency (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3:4b-instruct` | 100.0% | 45.0% | 100.0% | 80.0% | 50.0% | 100.0% | 11.28 |
| `granite3.3:2b` | 100.0% | 40.0% | 100.0% | 60.0% | 65.0% | 95.0% | 7.67 |
| `gemma3:4b` | 95.0% | 15.0% | 100.0% | 25.0% | 50.0% | 95.0% | 42.99 |
| `qwen2.5:3b-instruct` | 90.0% | 40.0% | 100.0% | 90.0% | 50.0% | 95.0% | 6.76 |
| `llama3.2:3b` | 90.0% | 40.0% | 100.0% | 55.0% | 55.0% | 95.0% | 9.83 |
| `qwen2.5:1.5b-instruct` | 90.0% | 15.0% | 100.0% | 30.0% | 55.0% | 95.0% | 3.23 |
| `qwen3:1.7b` | 85.0% | 35.0% | 100.0% | 85.0% | 60.0% | 95.0% | 7.75 |
| `gemma3:1b` | 65.0% | 15.0% | 100.0% | 55.0% | 50.0% | 95.0% | 17.61 |
| `granite3.1-moe:1b` | 65.0% | 0.0% | 100.0% | 30.0% | 50.0% | 95.0% | 1.73 |
| `llama3.2:1b` | 60.0% | 0.0% | 100.0% | 30.0% | 60.0% | 95.0% | 4.32 |

**Best model: `qwen3:4b-instruct`** — intent accuracy 100.0%, exact match 45.0%, mean latency 11.28s.

Intent confusion for `qwen3:4b-instruct` (rows = expected, columns = predicted):

| expected \ predicted | conversation | homeserver_inspection | live_api_request | matrix_question | out_of_scope |
| --- | --- | --- | --- | --- | --- |
| **conversation** | 2 | 0 | 0 | 0 | 0 |
| **homeserver_inspection** | 0 | 2 | 0 | 0 | 0 |
| **live_api_request** | 0 | 0 | 2 | 0 | 0 |
| **matrix_question** | 0 | 0 | 0 | 12 | 0 |
| **out_of_scope** | 0 | 0 | 0 | 0 | 2 |


## Retrieval subgraph evaluation

Retrieval is bound to the embedding model (`embeddinggemma`) and the built index, not the generation model, so there is no model sweep here — instead the `top_k` and relevance `threshold` knobs are swept over the **11** retrieval-evaluated cases. A retrieved chunk matches a gold entry when its source path and heading section both match; *facts overlap* is a deterministic keyword-overlap proxy over the matched evidence (no LLM judge).

| Config | k | Threshold | Hints | Hit@k | Recall@k | Precision@k | MRR | Facts overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k=3 | 3 | 0.300 | yes | 100.0% | 0.924 | 0.636 | 0.909 | 0.712 |
| k=5 (baseline) | 5 | 0.300 | yes | 100.0% | 0.924 | 0.548 | 0.909 | 0.712 |
| k=10 | 10 | 0.300 | yes | 100.0% | 0.924 | 0.518 | 0.909 | 0.712 |
| k=5 · threshold=0.2 | 5 | 0.200 | yes | 100.0% | 0.924 | 0.436 | 0.909 | 0.894 |
| k=5 · threshold=0.4 | 5 | 0.400 | yes | 81.8% | 0.712 | 0.632 | 0.773 | 0.576 |
| k=5 · threshold=0.5 | 5 | 0.500 | yes | 36.4% | 0.318 | 0.318 | 0.364 | 0.318 |
| k=5 · no hints | 5 | 0.300 | no | 90.9% | 0.833 | 0.455 | 0.795 | 0.712 |

**Real RAG subgraph verdict** (default settings: k=5, threshold=0.3, max_attempts=2) — 11/11 cases graded `strong`:

| Case | Grade | Attempts | Relevant chunks |
| --- | --- | --- | --- |
| matrix-001 | strong | 1 | 5 |
| matrix-002 | strong | 1 | 5 |
| matrix-003 | strong | 1 | 2 |
| matrix-004 | strong | 1 | 2 |
| matrix-005 | strong | 1 | 1 |
| matrix-006 | strong | 1 | 5 |
| matrix-007 | strong | 1 | 3 |
| matrix-008 | strong | 1 | 5 |
| matrix-009 | strong | 1 | 5 |
| matrix-010 | strong | 1 | 5 |
| matrix-011 | strong | 1 | 4 |
