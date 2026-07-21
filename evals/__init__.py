"""Offline evaluation harness for the Matrix docs agent.

Scores the two decision-making components the golden set at
``evals/questions.yaml`` targets, against deterministic ground truth:

- the **router node** (``matrix_docs_agent.agent.routing.classify_route``) — intent
  classification and soft retrieval hints. It runs on the generation LLM, so the
  router evaluation sweeps every model in ``docs/model-benchmark.md`` (plus a few
  extras).
- the **retrieval subgraph** (``matrix_docs_agent.rag``) — evidence retrieval over
  the ChromaDB index. Retrieval quality is bound to the embedding model, not the
  generation model, so it is evaluated once with a ``top_k`` / threshold sweep.

Everything here is deterministic scoring: no LLM-as-judge, no paid APIs, no cloud
evaluation service (see ``CLAUDE.md``). The harness only consumes the agent's public
seams; it never modifies agent runtime code.

Run it with the Typer CLI::

    uv run python -m evals retrieval   # retrieval metrics -> artifacts/evaluation
    uv run python -m evals router      # router model sweep -> artifacts/evaluation
    uv run python -m evals report      # render docs/evaluation.md from artifacts
    uv run python -m evals all         # retrieval + router + report
"""

from evals.dataset import (
    DEFAULT_DATASET_PATH,
    EvalCase,
    GoldEvidence,
    RouterExpectation,
    all_cases,
    load_dataset,
    retrieval_cases,
)

__all__ = [
    "DEFAULT_DATASET_PATH",
    "EvalCase",
    "GoldEvidence",
    "RouterExpectation",
    "all_cases",
    "load_dataset",
    "retrieval_cases",
]
