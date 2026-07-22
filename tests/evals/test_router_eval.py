"""Tests for router evaluation — scoring, aggregation, and error handling."""

from __future__ import annotations

from collections.abc import Callable

from matrix_docs_agent.agent.schemas import RouteDecision

from evals.dataset import EvalCase, RouterExpectation
from evals.router_eval import ERROR_LABEL, evaluate_router_model, sweep_router
from tests.evals.conftest import CannedRouteModel, RaisingRouteModel

_MATRIX = EvalCase(
    id="q-matrix",
    question="How does the since token make /sync incremental?",
    router=RouterExpectation(
        intent="matrix_question", corpus_hint="core", api_family_hint="client-server"
    ),
)
_OOS = EvalCase(
    id="q-oos",
    question="What is the tallest mountain in Europe?",
    router=RouterExpectation(intent="out_of_scope"),
)
_CASES = [_MATRIX, _OOS]


def _perfect_router(question: str) -> RouteDecision:
    if "sync" in question:
        return RouteDecision(
            intent="matrix_question", corpus_hint="core", api_family_hint="client-server"
        )
    return RouteDecision(intent="out_of_scope")


def _always_matrix(_question: str) -> RouteDecision:
    return RouteDecision(intent="matrix_question")


async def test_perfect_router_scores_full_marks(
    make_route_model: Callable[..., CannedRouteModel],
) -> None:
    model = make_route_model(_perfect_router)
    result = await evaluate_router_model(model, _CASES, model_name="fake")
    assert result.intent_accuracy == 1.0
    assert result.exact_match_accuracy == 1.0
    assert result.valid_output_rate == 1.0
    assert result.intent_confusion["matrix_question"] == {"matrix_question": 1}
    assert result.intent_confusion["out_of_scope"] == {"out_of_scope": 1}


async def test_partial_router_scores_are_averaged(
    make_route_model: Callable[..., CannedRouteModel],
) -> None:
    # Always predicts matrix_question: right for the matrix case, wrong for OOS,
    # and it misses the matrix case's hints (so exact-match fails there too).
    model = make_route_model(_always_matrix)
    result = await evaluate_router_model(model, _CASES, model_name="fake")
    assert result.intent_accuracy == 0.5
    assert result.corpus_hint_accuracy == 0.5  # OOS expects None, matrix expects "core"
    assert result.exact_match_accuracy == 0.0
    assert result.intent_confusion["out_of_scope"] == {"matrix_question": 1}


async def test_raising_model_is_recorded_not_fatal(
    make_raising_route_model: Callable[[], RaisingRouteModel],
) -> None:
    model = make_raising_route_model()
    result = await evaluate_router_model(model, _CASES, model_name="broken", repeats=3)
    assert result.valid_output_rate == 0.0
    assert result.intent_accuracy == 0.0
    assert all(case.error is not None for case in result.cases)
    # A failing first call is not repeated — exactly one timing is recorded.
    assert all(len(case.latencies) == 1 for case in result.cases)
    assert result.intent_confusion["matrix_question"] == {ERROR_LABEL: 1}


async def test_repeats_and_warmup_drive_latency_measurement(
    make_route_model: Callable[..., CannedRouteModel],
) -> None:
    model = make_route_model(_perfect_router)
    result = await evaluate_router_model(model, _CASES, model_name="fake", repeats=3, warmup=True)
    # Each successful case is timed `repeats` times; warm-up sets cold_start.
    assert all(len(case.latencies) == 3 for case in result.cases)
    assert result.cold_start_s is not None
    assert result.warm_p95_s >= result.warm_p50_s >= 0.0


async def test_no_warmup_leaves_cold_start_unset(
    make_route_model: Callable[..., CannedRouteModel],
) -> None:
    model = make_route_model(_perfect_router)
    result = await evaluate_router_model(model, _CASES, model_name="fake", warmup=False)
    assert result.cold_start_s is None
    assert all(len(case.latencies) == 1 for case in result.cases)


async def test_sweep_runs_each_model(
    make_route_model: Callable[..., CannedRouteModel],
) -> None:
    seen: list[str] = []
    results = await sweep_router(
        ["a", "b"],
        _CASES,
        model_factory=lambda _name: make_route_model(_perfect_router),
        on_model=seen.append,
    )
    assert [r.model for r in results] == ["a", "b"]
    assert seen == ["a", "b"]
