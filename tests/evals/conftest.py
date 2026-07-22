"""Fakes for the evaluation-harness tests — no Ollama, no index, deterministic.

Mirrors the agent suite's style (``services/agent/tests/conftest.py``): a fake chat
model whose ``with_structured_output`` returns a canned ``RouteDecision`` (optionally
per-question), a raising variant, and a canned retriever. Everything is injected into
the harness, so the scoring logic is exercised without any live backend.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field

from matrix_docs_agent.agent.schemas import RouteDecision
from matrix_docs_agent.rag.models import EvidenceChunk


def _last_human_text(inputs: Any) -> str:
    """Extract the final human message text from a structured-call input list."""
    if isinstance(inputs, list):
        for message in reversed(inputs):
            if isinstance(message, BaseMessage) and message.type == "human":
                return str(message.content)
    return ""


class CannedRouteModel(GenericFakeChatModel):
    """Returns a ``RouteDecision`` from an injected question -> decision function."""

    router_fn: Callable[[str], RouteDecision] = Field(
        default=lambda _q: RouteDecision(intent="matrix_question")
    )

    def with_structured_output(  # type: ignore[override]
        self, schema: Any, **kwargs: Any
    ) -> Runnable[Any, Any]:
        return RunnableLambda(lambda inputs: self.router_fn(_last_human_text(inputs)))


class RaisingRouteModel(GenericFakeChatModel):
    """Structured calls always fail — mimics an invalid/unreachable backend."""

    def with_structured_output(  # type: ignore[override]
        self, schema: Any, **kwargs: Any
    ) -> Runnable[Any, Any]:
        def _raise(_inputs: Any) -> Any:
            raise ConnectionError("ollama is down")

        return RunnableLambda(_raise)


class FakeRetriever:
    """Returns canned evidence per query; records calls."""

    def __init__(
        self,
        results: list[EvidenceChunk] | Callable[[str], list[EvidenceChunk]] | None = None,
    ) -> None:
        self._results = results if results is not None else []
        self.calls: list[tuple[str, int, dict[str, Any] | None]] = []

    async def search(
        self, query: str, k: int, *, where: dict[str, Any] | None = None
    ) -> list[EvidenceChunk]:
        self.calls.append((query, k, where))
        items = self._results(query) if callable(self._results) else self._results
        return list(items)[:k]


def make_chunk(
    *,
    text: str = "A room alias points to a room ID and the mapping can change over time.",
    title: str = "Room Aliases",
    heading_path: list[str] | None = None,
    source_url: str = "https://spec.matrix.org/v1.19/#room-aliases",
    score: float = 0.5,
    **kwargs: Any,
) -> EvidenceChunk:
    return EvidenceChunk(
        text=text,
        title=title,
        heading_path=heading_path
        if heading_path is not None
        else ["Matrix Specification", "Architecture", "Room structure", title],
        source_url=source_url,
        score=score,
        **kwargs,
    )


@pytest.fixture
def make_route_model() -> Callable[..., CannedRouteModel]:
    def _make(router_fn: Callable[[str], RouteDecision] | None = None) -> CannedRouteModel:
        model = CannedRouteModel(messages=iter([AIMessage(content="")]))
        if router_fn is not None:
            model.router_fn = router_fn
        return model

    return _make


@pytest.fixture
def make_raising_route_model() -> Callable[[], RaisingRouteModel]:
    def _make() -> RaisingRouteModel:
        return RaisingRouteModel(messages=iter([AIMessage(content="")]))

    return _make


@pytest.fixture
def make_fake_retriever() -> Callable[..., FakeRetriever]:
    def _make(
        results: list[EvidenceChunk] | Callable[[str], list[EvidenceChunk]] | None = None,
    ) -> FakeRetriever:
        return FakeRetriever(results)

    return _make
