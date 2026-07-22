"""Tests for the pure scoring functions (IR metrics + router aggregation)."""

from __future__ import annotations

from evals.dataset import GoldEvidence
from evals.metrics import (
    accuracy,
    confusion_matrix,
    hit_at_k,
    mean,
    mrr,
    percentile,
    precision_at_k,
    recall_at_k,
)
from tests.evals.conftest import make_chunk

# Gold: two distinct sections we expect to retrieve.
_GOLD = [
    GoldEvidence(path="/client-server-api/", section_contains="Room aliases", required_facts=[]),
    GoldEvidence(path="/rooms/", section_contains="Version 7", required_facts=[]),
]

_ALIAS = make_chunk(
    source_url="https://spec.matrix.org/v1.19/client-server-api/#room-aliases",
    heading_path=["Client-Server API", "Rooms", "Room aliases"],
)
_V7 = make_chunk(
    source_url="https://spec.matrix.org/v1.19/rooms/v7/#x",
    heading_path=["Room Version 7"],
)
_NOISE = make_chunk(
    source_url="https://spec.matrix.org/v1.19/server-server-api/#transactions",
    heading_path=["Server-Server API", "Transactions"],
)


def test_hit_at_k_respects_the_cutoff() -> None:
    ranked = [_NOISE, _NOISE, _ALIAS]
    assert hit_at_k(ranked, _GOLD, k=2) == 0.0
    assert hit_at_k(ranked, _GOLD, k=3) == 1.0


def test_recall_at_k_is_fraction_of_gold_covered() -> None:
    ranked = [_ALIAS, _NOISE, _V7]
    assert recall_at_k(ranked, _GOLD, k=1) == 0.5  # only the alias section
    assert recall_at_k(ranked, _GOLD, k=3) == 1.0  # both gold sections covered


def test_precision_at_k_is_relevant_over_retrieved() -> None:
    ranked = [_ALIAS, _NOISE, _V7]
    assert precision_at_k(ranked, _GOLD, k=3) == 2 / 3
    assert precision_at_k([], _GOLD, k=3) == 0.0


def test_mrr_uses_first_relevant_rank() -> None:
    assert mrr([_NOISE, _ALIAS, _V7], _GOLD) == 0.5  # first relevant at rank 2
    assert mrr([_ALIAS], _GOLD) == 1.0
    assert mrr([_NOISE], _GOLD) == 0.0


def test_accuracy_and_mean() -> None:
    assert accuracy([("a", "a"), ("b", "c")]) == 0.5
    assert accuracy([]) == 0.0
    assert mean([1.0, 0.0, 0.5]) == 0.5
    assert mean([]) == 0.0


def test_percentile_interpolates() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 50) == 0.0


def test_confusion_matrix_counts_expected_vs_predicted() -> None:
    pairs = [
        ("matrix_question", "matrix_question"),
        ("matrix_question", "out_of_scope"),
        ("conversation", "conversation"),
    ]
    matrix = confusion_matrix(pairs)
    assert matrix["matrix_question"] == {"matrix_question": 1, "out_of_scope": 1}
    assert matrix["conversation"] == {"conversation": 1}
