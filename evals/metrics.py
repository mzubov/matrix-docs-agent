"""Pure scoring functions — deterministic, dependency-injected inputs only.

Two families:

- **Retrieval (IR) metrics** over a ranked ``list[EvidenceChunk]`` versus a case's
  ``gold_evidence``. A retrieved chunk is *relevant* if it matches any gold entry
  (``evals.matching.chunk_matches_gold``); a gold entry is *covered* if any top-k
  chunk matches it.
- **Router aggregation** over expected/predicted pairs (accuracy, per-intent
  confusion matrix).

Kept free of I/O so it is trivially unit-testable without Ollama or the index.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import TypeVar

from matrix_docs_agent.rag.models import EvidenceChunk

from evals.dataset import GoldEvidence
from evals.matching import chunk_matches_gold

#: Label type for confusion-matrix aggregation (kept generic over any hashable).
_Label = TypeVar("_Label", bound=Hashable)


def relevance_flags(ranked: Sequence[EvidenceChunk], gold: Sequence[GoldEvidence]) -> list[bool]:
    """Per-position relevance: True where a chunk matches at least one gold entry."""
    return [any(chunk_matches_gold(chunk, g) for g in gold) for chunk in ranked]


def hit_at_k(ranked: Sequence[EvidenceChunk], gold: Sequence[GoldEvidence], k: int) -> float:
    """1.0 if any of the top-k chunks is relevant, else 0.0."""
    return 1.0 if any(relevance_flags(ranked[:k], gold)) else 0.0


def recall_at_k(ranked: Sequence[EvidenceChunk], gold: Sequence[GoldEvidence], k: int) -> float:
    """Fraction of gold evidence entries covered by the top-k chunks."""
    if not gold:
        return 0.0
    top = ranked[:k]
    covered = sum(1 for g in gold if any(chunk_matches_gold(c, g) for c in top))
    return covered / len(gold)


def precision_at_k(ranked: Sequence[EvidenceChunk], gold: Sequence[GoldEvidence], k: int) -> float:
    """Fraction of the retrieved top-k chunks that are relevant.

    Normalised by the number actually retrieved (``min(k, len(ranked))``) so a
    retriever that returns fewer than ``k`` hits is not spuriously penalised.
    """
    top = ranked[:k]
    if not top:
        return 0.0
    relevant = sum(1 for c in top if any(chunk_matches_gold(c, g) for g in gold))
    return relevant / len(top)


def mrr(ranked: Sequence[EvidenceChunk], gold: Sequence[GoldEvidence]) -> float:
    """Reciprocal rank (1-indexed) of the first relevant chunk; 0.0 if none."""
    for rank, chunk in enumerate(ranked, start=1):
        if any(chunk_matches_gold(chunk, g) for g in gold):
            return 1.0 / rank
    return 0.0


def accuracy(pairs: Sequence[tuple[object, object]]) -> float:
    """Share of (expected, predicted) pairs that are equal."""
    if not pairs:
        return 0.0
    return sum(1 for expected, predicted in pairs if expected == predicted) / len(pairs)


def confusion_matrix(
    pairs: Sequence[tuple[_Label, _Label]],
) -> dict[_Label, dict[_Label, int]]:
    """Nested ``{expected: {predicted: count}}`` map over label pairs."""
    matrix: dict[_Label, dict[_Label, int]] = defaultdict(lambda: defaultdict(int))
    for expected, predicted in pairs:
        matrix[expected][predicted] += 1
    return {expected: dict(row) for expected, row in matrix.items()}


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 for an empty sequence."""
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated ``q``-th percentile (0–100); 0.0 for an empty sequence.

    Used for warm-latency p50/p95 without pulling in numpy.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac
