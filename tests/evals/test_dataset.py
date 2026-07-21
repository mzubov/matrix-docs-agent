"""Tests for loading and typing the golden set (`evals/questions.yaml`)."""

from __future__ import annotations

from evals.dataset import all_cases, load_dataset, retrieval_cases


def test_load_dataset_parses_header_and_cases() -> None:
    dataset = load_dataset()
    assert dataset.version == 1
    assert dataset.spec_version == "v1.19"
    assert len(dataset.cases) == 20  # 11 retrieval-evaluated + 9 router-only


def test_retrieval_cases_are_the_evaluate_true_subset() -> None:
    retrieval = retrieval_cases()
    assert len(retrieval) == 11
    assert all(case.evaluate_retrieval for case in retrieval)
    assert {c.id for c in retrieval} == {f"matrix-{n:03d}" for n in range(1, 12)}


def test_every_retrieval_case_has_gold_evidence() -> None:
    for case in retrieval_cases():
        assert case.retrieval.gold_evidence, case.id
        for gold in case.retrieval.gold_evidence:
            assert gold.path.startswith("/")
            assert gold.section_contains
            assert gold.required_facts


def test_router_expectation_fields_are_typed() -> None:
    by_id = {case.id: case for case in all_cases()}

    clarify = by_id["clarify-001"]
    assert clarify.router.intent == "matrix_question"
    assert clarify.router.needs_clarification is True
    assert clarify.router.clarification_question == "required_non_empty"
    assert clarify.evaluate_retrieval is False

    oos = by_id["out-of-scope-001"]
    assert oos.router.intent == "out_of_scope"
    assert oos.router.corpus_hint is None

    sync = by_id["matrix-002"]
    assert sync.router.corpus_hint == "core"
    assert sync.router.api_family_hint == "client-server"
