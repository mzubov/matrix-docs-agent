"""Router-node evaluation — sweep the generation LLM over the golden set.

The router (``matrix_docs_agent.agent.routing.classify_route``) is the agent's one
autonomous-decision node and it runs on the generation model, so this is where the
``docs/model-benchmark.md`` model sweep applies. For each model we classify every
golden case (single-turn) and score the structured decision against the expected
``router`` block: intent, the clarification flag/question, and the soft corpus /
api-family hints. Per-model we also record the **valid-structured-output rate**
(small models sometimes emit unparseable output — recorded, never fatal) and mean
per-call latency.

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
from evals.metrics import confusion_matrix, mean

#: Label used for a failed/unparseable structured call in the intent confusion map.
ERROR_LABEL = "ERROR"


class RouterCaseResult(BaseModel):
    """Scored outcome of routing one case with one model."""

    case_id: str
    question: str
    expected: RouterExpectation
    predicted: RouteDecision | None = None
    error: str | None = None
    latency_s: float = 0.0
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
    mean_latency_s: float = 0.0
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
    latency_s: float,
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
        latency_s=latency_s,
        intent_correct=intent_correct,
        needs_clarification_correct=needs_clar,
        clarification_ok=clar_ok,
        corpus_hint_correct=corpus_ok,
        api_family_hint_correct=api_ok,
        exact_match=bool(intent_correct and needs_clar and clar_ok and corpus_ok and api_ok),
    )


async def run_router_case(model: BaseChatModel, case: EvalCase) -> RouterCaseResult:
    """Classify a single case, timing the call and capturing any failure."""
    start = time.perf_counter()
    try:
        decision = await classify_route(model, [HumanMessage(content=case.question)])
        latency = time.perf_counter() - start
        return score_case(case, decision, error=None, latency_s=latency)
    except Exception as exc:  # noqa: BLE001 - a bad structured output is a recorded result
        latency = time.perf_counter() - start
        return score_case(case, None, error=f"{type(exc).__name__}: {exc}", latency_s=latency)


def _aggregate(model_name: str, results: list[RouterCaseResult]) -> RouterModelResult:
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
        mean_latency_s=mean([r.latency_s for r in results]),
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
    model: BaseChatModel, cases: Sequence[EvalCase], *, model_name: str
) -> RouterModelResult:
    """Run and aggregate the router evaluation for one already-built model."""
    results = [await run_router_case(model, case) for case in cases]
    return _aggregate(model_name, results)


def _default_model_factory(model_name: str) -> BaseChatModel:
    return build_chat_model(AgentSettings(generation_model=model_name))


async def sweep_router(
    model_names: Sequence[str],
    cases: Sequence[EvalCase],
    *,
    model_factory: Callable[[str], BaseChatModel] = _default_model_factory,
    on_model: Callable[[str], None] | None = None,
) -> list[RouterModelResult]:
    """Evaluate the router across several models.

    ``model_factory`` builds a chat model from its name (defaults to a real
    ``ChatOllama`` via ``build_chat_model``); tests inject a factory returning
    canned fakes. ``on_model`` is an optional progress callback.
    """
    sweep: list[RouterModelResult] = []
    for name in model_names:
        if on_model is not None:
            on_model(name)
        model = model_factory(name)
        sweep.append(await evaluate_router_model(model, cases, model_name=name))
    return sweep
