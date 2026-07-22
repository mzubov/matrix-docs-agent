# Agent evaluation: router node and retrieval subgraph

_Generated: 2026-07-22T08:56:30+00:00_

This report evaluates the two decision-making components of the agentic RAG workflow against the golden set:

- the **router node** — the LLM intent classifier that chooses the agent's path;
- the **retrieval subgraph** — the modular RAG retrieval over the Matrix spec index.

All scoring is deterministic: matched against golden ground truth, with no LLM-as-judge and no cloud evaluation service (per `CLAUDE.md`).

Golden set: `data/questions.yaml` — 20 cases (11 retrieval-evaluated), spec `v1.19`.

## Key findings

- **Router — highest measured quality:** `qwen3:4b-instruct` at 100.0% intent accuracy (45.0% exact match), warm p50 8.18s.
- **Router — best quality/latency trade-off:** `granite3.3:2b` matches the top 100.0% intent accuracy at a faster warm p50 (5.50s vs 8.18s) — the trade-off the speed-only benchmark could not surface.
- **Router — structured-output robustness:** every model returned parseable structured output on every case.
- **Retrieval — k plateaus early:** recall is identical at k=3 and k=10 (0.924), so the gold section is almost always in the top few hits — raising `top_k` adds noise, not coverage.
- **Retrieval — correct hints help:** correctly supplied **golden** corpus/api-family hints lift recall from 0.833 to 0.924 (+0.091). This shows correct hints improve retrieval; it is an upper bound, since the best router only reaches ~50% API-hint accuracy, so the live gain will be smaller.
- **Retrieval — threshold is sensitive:** recall falls to 0.318 at threshold 0.500; the calibrated 0.3 sits below that cliff, so raising it to be stricter would drop real evidence.

## Router node evaluation

Classified all **20** golden cases with each of **10** generation models. *Intent acc* is the primary metric (the routing decision that changes the agent's path); *exact match* additionally requires the clarification flag/question and both soft hints to match. *Valid output* is the share of cases returning parseable structured output. *Corpus/API hint* accuracy is exact-equality against the golden hints — the soft, best-effort part of the decision. Latency is CPU, warm: one discarded warm-up per model (its time reported as *cold start*), then several timed runs per case reported as p50/p95.

| Model | Intent acc | Exact match | Valid output | Corpus hint | API hint | Clarify flag | Warm p50 (s) | Warm p95 (s) | Cold start (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3:4b-instruct` | 100.0% | 45.0% | 100.0% | 80.0% | 50.0% | 100.0% | 8.18 | 12.90 | 56.3 |
| `granite3.3:2b` | 100.0% | 35.0% | 100.0% | 65.0% | 60.0% | 95.0% | 5.50 | 8.82 | 37.1 |
| `gemma3:4b` | 95.0% | 15.0% | 100.0% | 25.0% | 50.0% | 95.0% | 9.73 | 72.26 | 75.6 |
| `qwen2.5:3b-instruct` | 90.0% | 40.0% | 100.0% | 90.0% | 50.0% | 95.0% | 4.11 | 7.08 | 41.7 |
| `llama3.2:3b` | 90.0% | 40.0% | 100.0% | 50.0% | 55.0% | 95.0% | 6.96 | 10.65 | 41.6 |
| `qwen2.5:1.5b-instruct` | 90.0% | 10.0% | 100.0% | 25.0% | 50.0% | 95.0% | 1.41 | 2.29 | 17.1 |
| `qwen3:1.7b` | 85.0% | 35.0% | 100.0% | 90.0% | 60.0% | 95.0% | 4.78 | 8.49 | 24.3 |
| `gemma3:1b` | 65.0% | 15.0% | 100.0% | 55.0% | 50.0% | 95.0% | 6.51 | 28.20 | 22.7 |
| `granite3.1-moe:1b` | 65.0% | 0.0% | 100.0% | 30.0% | 50.0% | 95.0% | 0.88 | 1.52 | 11.6 |
| `llama3.2:1b` | 60.0% | 0.0% | 100.0% | 30.0% | 55.0% | 95.0% | 2.59 | 4.18 | 20.4 |

**Highest measured quality: `qwen3:4b-instruct`** — 100.0% intent accuracy, 45.0% exact match (warm p50 8.18s).
**Best quality/latency trade-off: `granite3.3:2b`** — same 100.0% intent accuracy at a faster warm p50 (5.50s vs 8.18s).

Clarification behaviour is exercised by a **single** case (`clarify-001`): 1/10 models both raised the clarification flag and returned a non-empty question. This is a smoke test, not a robust clarification evaluation — the *Clarify flag* column above is the clarification-flag accuracy over all cases (dominated by the many cases that should **not** clarify).

Intent confusion for `qwen3:4b-instruct` (rows = expected, columns = predicted):

| expected \ predicted | conversation | homeserver_inspection | live_api_request | matrix_question | out_of_scope |
| --- | --- | --- | --- | --- | --- |
| **conversation** | 2 | 0 | 0 | 0 | 0 |
| **homeserver_inspection** | 0 | 2 | 0 | 0 | 0 |
| **live_api_request** | 0 | 0 | 2 | 0 | 0 |
| **matrix_question** | 0 | 0 | 0 | 12 | 0 |
| **out_of_scope** | 0 | 0 | 0 | 0 | 2 |


## Retrieval subgraph evaluation

Retrieval is bound to the embedding model (`embeddinggemma`) and the built index, not the generation model, so there is no model sweep here — instead the `top_k` and relevance `threshold` knobs are swept over the **11** retrieval-evaluated cases. A retrieved chunk matches a gold entry when its source path and heading section both match. Two caveats on the metrics: *Precision@k* is **section-match** precision (a chunk on the right section counts as relevant even if that particular chunk lacks the required fact), and the hinted configs use the **golden** corpus/API-family hints — an upper bound a real router only approximates. Treat **Recall@k** and **facts overlap** (a deterministic keyword-overlap proxy, no LLM judge) as the primary signals.

| Config | k | Threshold | Hints | Hit@k | Recall@k | Precision@k | MRR | Facts overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k=3 | 3 | 0.300 | golden | 100.0% | 0.924 | 0.636 | 0.909 | 0.712 |
| k=5 (baseline) | 5 | 0.300 | golden | 100.0% | 0.924 | 0.548 | 0.909 | 0.712 |
| k=10 | 10 | 0.300 | golden | 100.0% | 0.924 | 0.518 | 0.909 | 0.712 |
| k=5 · threshold=0.2 | 5 | 0.200 | golden | 100.0% | 0.924 | 0.436 | 0.909 | 0.894 |
| k=5 · threshold=0.4 | 5 | 0.400 | golden | 81.8% | 0.712 | 0.632 | 0.773 | 0.576 |
| k=5 · threshold=0.5 | 5 | 0.500 | golden | 36.4% | 0.318 | 0.318 | 0.364 | 0.318 |
| k=5 · no hints | 5 | 0.300 | none | 90.9% | 0.833 | 0.455 | 0.795 | 0.712 |

**Weak retrieval cases** (baseline k=5, threshold=0.3, golden hints) — where the golden-set score exposes incomplete evidence the aggregate hides:

| Case | Recall@k | Facts overlap | Diagnostic |
| --- | --- | --- | --- |
| matrix-004 | 1.000 | 0.000 | Gold section matched but its required facts are absent from the retrieved chunk text — section-level match is permissive, or the fact sits in a neighbouring chunk. |
| matrix-006 | 0.500 | 0.500 | Only part of the gold evidence retrieved (recall 0.50) — a required section was not returned. |
| matrix-007 | 1.000 | 0.000 | Gold section matched but its required facts are absent from the retrieved chunk text — section-level match is permissive, or the fact sits in a neighbouring chunk. |
| matrix-011 | 0.667 | 0.333 | Only part of the gold evidence retrieved (recall 0.67) — a required section was not returned. |

### Runtime retrieval self-assessment

The RAG subgraph's own deterministic grader (default settings: k=5, threshold=0.3, max_attempts=2) marked **11/11** cases `strong`. Because the evaluation invokes it without an `expected_kind`, `strong` here means only *at least one chunk cleared the 0.3 similarity threshold* — not that the evidence is correct or complete:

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

So the runtime grader classified **every** case as strong, yet the golden-set evaluation found incomplete evidence in several (recall 0.924, facts overlap 0.712 at baseline). The score-based grader is a good **empty-retrieval detector**, but it is not a measure of semantic completeness — which is exactly what the offline golden-set scoring adds.
