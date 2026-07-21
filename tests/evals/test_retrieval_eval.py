"""Tests for retrieval evaluation — scoring against a canned retriever."""

from __future__ import annotations

from collections.abc import Callable

from evals.dataset import EvalCase, GoldEvidence, RetrievalExpectation, RouterExpectation
from evals.retrieval_eval import (
    RetrievalConfig,
    evaluate_config,
    run_retrieval_case,
)
from tests.evals.conftest import FakeRetriever, make_chunk

_GOLD_CHUNK = make_chunk(
    text="A room alias points to a room ID, and that mapping can change over time.",
    source_url="https://spec.matrix.org/v1.19/#room-aliases",
    heading_path=["Matrix Specification", "Architecture", "Room structure", "Room Aliases"],
    score=0.55,
)
_NOISE_CHUNK = make_chunk(
    text="Megolm ratchet details unrelated to aliases.",
    source_url="https://spec.matrix.org/v1.19/olm-megolm/megolm/#background",
    heading_path=["Megolm", "Background"],
    score=0.12,
)

_CASE = EvalCase(
    id="matrix-001",
    question="What is the difference between a Matrix room ID and a room alias?",
    router=RouterExpectation(intent="matrix_question", corpus_hint="core"),
    retrieval=RetrievalExpectation(
        evaluate=True,
        gold_evidence=[
            GoldEvidence(
                path="/",
                section_contains="Room Aliases",
                required_facts=[
                    "A room alias points to a room ID.",
                    "The alias-to-room-ID mapping can change.",
                ],
            )
        ],
    ),
)

_CONFIG = RetrievalConfig(label="k=5", top_k=5, threshold=0.3)


async def test_run_retrieval_case_matches_gold_and_scores(
    make_fake_retriever: Callable[..., FakeRetriever],
) -> None:
    retriever = make_fake_retriever([_GOLD_CHUNK, _NOISE_CHUNK])
    result = await run_retrieval_case(retriever, _CASE, _CONFIG)
    assert result.hit == 1.0
    assert result.recall == 1.0  # the single gold section is covered
    assert result.mrr == 1.0  # gold chunk is ranked first
    # The noise chunk scores 0.12 < 0.3 threshold, so only the gold chunk survives.
    assert [c.relevant for c in result.retrieved] == [True]
    assert result.precision == 1.0
    assert result.facts_overlap == 1.0


async def test_threshold_filters_out_low_score_chunks(
    make_fake_retriever: Callable[..., FakeRetriever],
) -> None:
    retriever = make_fake_retriever([_NOISE_CHUNK])  # 0.12 only
    strict = RetrievalConfig(label="strict", top_k=5, threshold=0.3)
    result = await run_retrieval_case(retriever, _CASE, strict)
    assert result.hit == 0.0
    assert result.recall == 0.0
    assert result.retrieved == []


async def test_evaluate_config_aggregates_means(
    make_fake_retriever: Callable[..., FakeRetriever],
) -> None:
    retriever = make_fake_retriever([_GOLD_CHUNK, _NOISE_CHUNK])
    config_result = await evaluate_config(retriever, [_CASE], _CONFIG)
    assert config_result.mean_hit == 1.0
    assert config_result.mean_recall == 1.0
    assert config_result.top_k == 5
    assert len(config_result.cases) == 1


async def test_use_hints_toggles_the_where_filter(
    make_fake_retriever: Callable[..., FakeRetriever],
) -> None:
    retriever = make_fake_retriever([_GOLD_CHUNK])
    await run_retrieval_case(retriever, _CASE, RetrievalConfig(label="h", top_k=5, threshold=0.3))
    await run_retrieval_case(
        retriever, _CASE, RetrievalConfig(label="n", top_k=5, threshold=0.3, use_hints=False)
    )
    # First call carries the corpus hint filter; second passes no filter.
    assert retriever.calls[0][2] == {"corpus": "core"}
    assert retriever.calls[1][2] is None
