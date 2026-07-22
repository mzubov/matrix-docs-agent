"""Router-node evaluation — sweep the generation LLM over the golden set.

The router (``matrix_docs_agent.agent.routing.classify_route``) is the agent's one
autonomous-decision node and it runs on the generation model, so this is where the
``docs/model-benchmark.md`` model sweep applies. For each model we classify every
golden case (single-turn) and score the structured decision against the expected
``router`` block: intent, the clarification flag/question, and the soft corpus /
api-family hints. Per-model we also record the **valid-structured-output rate**
(small models sometimes emit unparseable output — recorded, never fatal).

Latency is measured carefully so cold model loading does not distort the averages:
one warm-up call per model is timed as the **cold-start** cost and discarded, then
each case is classified ``repeats`` times and the **warm** distribution is reported
as p50/p95 (a single run per case with the model temperature at 0.1 is not a
reliable latency estimate).

Both the model and the cases are injected, so the aggregation logic is unit-tested
with a canned fake and no Ollama.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from matrix_docs_agent.agent.routing import classify_route
from matrix_docs_agent.agent.schemas import RouteDecision
from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.infrastructure.llm import build_chat_model

from evals.dataset import CLARIFICATION_REQUIRED, EvalCase, RouterExpectation
from evals.metrics import confusion_matrix, mean, percentile

#: Label used for a failed/unparseable structured call in the intent confusion map.
ERROR_LABEL = "ERROR"


class RouterCaseResult(BaseModel):
    """Scored outcome of routing one case with one model.

    ``latencies`` holds every warm timing for the case (``repeats`` of them); the
    decision scored is the first repeat's.
    """

    case_id: str
    question: str
    expected: RouterExpectation
    predicted: RouteDecision | None = None
    error: str | None = None
    latencies: list[float] = Field(default_factory=list)
    intent_correct: bool = False
    needs_clarification_correct: bool = False
    clarification_ok: bool = False
    corpus_hint_correct: bool = False
    api_family_hint_correct: bool = False
    exact_match: bool = False


class RouterModelResult(BaseModel):
    """Aggregated router metrics for a single model over all cases."""

    model: str
    cases: list[RouterCaseResult] = Field(default_factory=list)
    intent_accuracy: float = 0.0
    needs_clarification_accuracy: float = 0.0
    clarification_accuracy: float = 0.0
    corpus_hint_accuracy: float = 0.0
    api_family_hint_accuracy: float = 0.0
    exact_match_accuracy: float = 0.0
    valid_output_rate: float = 0.0
    #: Warm latency (cold-start warm-up excluded), over all case repeats.
    mean_latency_s: float = 0.0
    warm_p50_s: float = 0.0
    warm_p95_s: float = 0.0
    #: One timed warm-up call per model; captures the model-load cost separately.
    cold_start_s: float | None = None
    intent_confusion: dict[str, dict[str, int]] = Field(default_factory=dict)


def _score_clarification(expected: RouterExpectation, predicted: RouteDecision | None) -> bool:
    """Clarification correctness.

    When the case requires a clarification, the model must flag it *and* return a
    non-empty question. When it does not, the field is not asserted (always ``True``).
    """
    if expected.clarification_question != CLARIFICATION_REQUIRED:
        return True
    if predicted is None or not predicted.needs_clarification:
        return False
    return bool(predicted.clarification_question and predicted.clarification_question.strip())


def score_case(
    case: EvalCase,
    predicted: RouteDecision | None,
    *,
    error: str | None,
    latencies: list[float],
) -> RouterCaseResult:
    """Compare one prediction against the case's expected router block."""
    expected = case.router
    intent_correct = predicted is not None and predicted.intent == expected.intent
    needs_clar = predicted is not None and (
        predicted.needs_clarification == expected.needs_clarification
    )
    clar_ok = _score_clarification(expected, predicted)
    corpus_ok = predicted is not None and predicted.corpus_hint == expected.corpus_hint
    api_ok = predicted is not None and predicted.api_family_hint == expected.api_family_hint
    return RouterCaseResult(
        case_id=case.id,
        question=case.question,
        expected=expected,
        predicted=predicted,
        error=error,
        latencies=latencies,
        intent_correct=intent_correct,
        needs_clarification_correct=needs_clar,
        clarification_ok=clar_ok,
        corpus_hint_correct=corpus_ok,
        api_family_hint_correct=api_ok,
        exact_match=bool(intent_correct and needs_clar and clar_ok and corpus_ok and api_ok),
    )


async def _timed_classify(
    model: BaseChatModel, question: str
) -> tuple[RouteDecision | None, str | None, float]:
    """One timed structured call; returns (decision, error, latency_s)."""
    start = time.perf_counter()
    try:
        decision = await classify_route(model, [HumanMessage(content=question)])
        return decision, None, time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001 - a bad structured output is a recorded result
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - start


async def run_router_case(
    model: BaseChatModel, case: EvalCase, *, repeats: int = 1
) -> RouterCaseResult:
    """Classify a case ``repeats`` times; score the first run, time all of them.

    A failing first call is recorded and not repeated (a broken structured call has
    no meaningful latency distribution).
    """
    decision, error, first_latency = await _timed_classify(model, case.question)
    latencies = [first_latency]
    if error is None:
        for _ in range(max(1, repeats) - 1):
            _, _, latency = await _timed_classify(model, case.question)
            latencies.append(latency)
    return score_case(case, decision, error=error, latencies=latencies)


def _aggregate(
    model_name: str, results: list[RouterCaseResult], *, cold_start_s: float | None
) -> RouterModelResult:
    warm_latencies = [latency for r in results for latency in r.latencies]
    return RouterModelResult(
        model=model_name,
        cases=results,
        intent_accuracy=mean([r.intent_correct for r in results]),
        needs_clarification_accuracy=mean([r.needs_clarification_correct for r in results]),
        clarification_accuracy=mean([r.clarification_ok for r in results]),
        corpus_hint_accuracy=mean([r.corpus_hint_correct for r in results]),
        api_family_hint_accuracy=mean([r.api_family_hint_correct for r in results]),
        exact_match_accuracy=mean([r.exact_match for r in results]),
        valid_output_rate=mean([r.error is None for r in results]),
        mean_latency_s=mean(warm_latencies),
        warm_p50_s=percentile(warm_latencies, 50),
        warm_p95_s=percentile(warm_latencies, 95),
        cold_start_s=cold_start_s,
        intent_confusion=confusion_matrix(
            [
                (
                    r.expected.intent,
                    r.predicted.intent if r.predicted is not None else ERROR_LABEL,
                )
                for r in results
            ]
        ),
    )


async def evaluate_router_model(
    model: BaseChatModel,
    cases: Sequence[EvalCase],
    *,
    model_name: str,
    repeats: int = 1,
    warmup: bool = False,
) -> RouterModelResult:
    """Run and aggregate the router evaluation for one already-built model.

    When ``warmup`` is set, one initial call is timed as ``cold_start_s`` and its
    result discarded, so the reported warm latencies exclude model-load cost.
    """
    cold_start_s: float | None = None
    if warmup and cases:
        _, _, cold_start_s = await _timed_classify(model, cases[0].question)
    results = [await run_router_case(model, case, repeats=repeats) for case in cases]
    return _aggregate(model_name, results, cold_start_s=cold_start_s)


def _default_model_factory(model_name: str) -> BaseChatModel:
    return build_chat_model(AgentSettings(generation_model=model_name))


async def sweep_router(
    model_names: Sequence[str],
    cases: Sequence[EvalCase],
    *,
    model_factory: Callable[[str], BaseChatModel] = _default_model_factory,
    on_model: Callable[[str], None] | None = None,
    repeats: int = 1,
    warmup: bool = False,
) -> list[RouterModelResult]:
    """Evaluate the router across several models.

    ``model_factory`` builds a chat model from its name (defaults to a real
    ``ChatOllama`` via ``build_chat_model``); tests inject a factory returning
    canned fakes. ``on_model`` is an optional progress callback. ``repeats`` and
    ``warmup`` control the latency measurement (see ``evaluate_router_model``).
    """
    sweep: list[RouterModelResult] = []
    for name in model_names:
        if on_model is not None:
            on_model(name)
        model = model_factory(name)
        sweep.append(
            await evaluate_router_model(
                model, cases, model_name=name, repeats=repeats, warmup=warmup
            )
        )
    return sweep
