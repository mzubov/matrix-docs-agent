# Generation model benchmark (CPU)

Local Ollama, CPU-only. Two metrics: generation speed on a short prompt, and
**time-to-first-token (TTFT)** on the real synthesis prompt (~2,607 tokens, 5
retrieved chunks). TTFT dominates perceived latency — on CPU no answer token
appears until the whole evidence prompt is prefilled.

| Model | Size | Short gen | **Large TTFT** | Large gen |
|---|---|---|---|---|
| **granite3.1-moe:1b** ⚡ | 1.4 GB | **29.9 tok/s** | **53 s** | **12.7 tok/s** |
| llama3.2:1b | 1.3 GB | 11.0 tok/s | 80 s | 7.7 tok/s |
| qwen2.5:1.5b-instruct | 1.0 GB | 12.9 tok/s | 91 s | 9.0 tok/s |
| qwen3:1.7b | 1.4 GB | 9.4 tok/s | 99 s | 6.1 tok/s |
| llama3.2:3b | 2.0 GB | 6.3 tok/s | 178 s | 3.7 tok/s |
| qwen2.5:3b-instruct | 1.9 GB | 4.9 tok/s | ~210 s\* | 4.2 tok/s |
| qwen3:4b-instruct | 2.5 GB | ~3.5 tok/s | ~90–110 s\*\* | ~3.5 tok/s |

\* / \*\* measured under heavier load / an earlier lighter-load run; absolutes drift
with CPU thermal/RAM state, so trust the within-run ranking, not exact seconds.

This table ranks **synthesis speed only**. `granite3.1-moe:1b` (⚡ above) is the
fastest: MoE (1B total, ~400M active/token) → ~2× faster TTFT and ~3.6× faster
streaming than the 4B, and it beats every dense 1–3B model. Dense 3B models were
slower than the 4B on TTFT, so size ≠ speed here.

**Default: `granite3.3:2b`** (not in the table above). It was picked on the *router*
evaluation, not this speed benchmark: the router node runs on the generation model,
and `granite3.1-moe:1b` classified intent correctly on only 65 % of the golden set
versus 100 % for `granite3.3:2b`, which was the best router quality/latency trade-off
(see [evaluation.md](evaluation.md)).

> ⚠️ **Caveat:** `granite3.3:2b` is a dense 2B model, and its **synthesis TTFT on the
> large evidence prompt was not benchmarked** — the very dimension this table warns
> about (dense models are slower to first token on CPU). It is likely slower to
> synthesize than the MoE. Revisit if answer latency regresses; for a
> latency-first deployment, `granite3.1-moe:1b` remains the fastest synthesizer.
