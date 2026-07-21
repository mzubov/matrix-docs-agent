"""Shared fakes and factory fixtures for the agent test suite.

`StructuredFakeChatModel` stands in for the real ChatOllama: its
`with_structured_output` returns canned routing/planning objects, while its
inherited streaming yields the answer text token-by-token (whitespace-split) so
token-count assertions hold. `FakeRetriever` returns canned evidence without an
index or network. Fixtures expose factories so tests parametrize behaviour.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph.state import CompiledStateGraph
from pydantic import Field

from matrix_docs_agent.agent.graph import build_graph
from matrix_docs_agent.agent.schemas import RagTask, RouteDecision, TaskPlan
from matrix_docs_agent.rag.models import EvidenceChunk
from matrix_docs_agent.rag.subgraph import build_rag_subgraph

DEFAULT_ANSWER = "A homeserver stores account data and federates. [E1]"


def _answer_iter(answers: Iterable[str] | None) -> Iterator[AIMessage]:
    source = [DEFAULT_ANSWER] if answers is None else answers
    return (AIMessage(content=text) for text in source)


class StructuredFakeChatModel(GenericFakeChatModel):
    """Fake chat model that also answers structured routing/planning calls.

    `seen` records the message list handed to each synthesizer (`_generate`)
    call, so tests can assert the synthesizer saw prior conversation turns.
    """

    route_decision: RouteDecision = RouteDecision(intent="matrix_question")
    task_plan: TaskPlan | None = None
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def with_structured_output(  # type: ignore[override]
        self, schema: Any, **kwargs: Any
    ) -> Runnable[Any, Any]:
        if schema is RouteDecision:
            value: Any = self.route_decision
        elif schema is TaskPlan:
            value = self.task_plan or TaskPlan(tasks=[RagTask(id="t1", objective="q")])
        else:  # pragma: no cover - unused schema
            value = None
        return RunnableLambda(lambda _inputs: value)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:  # type: ignore[override]
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


class RaisingFakeChatModel(GenericFakeChatModel):
    """Every model interaction fails, mimicking an unreachable Ollama backend."""

    def with_structured_output(  # type: ignore[override]
        self, schema: Any, **kwargs: Any
    ) -> Runnable[Any, Any]:
        def _raise(_inputs: Any) -> Any:
            raise ConnectionError("ollama is down")

        return RunnableLambda(_raise)

    def _generate(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise ConnectionError("ollama is down")

    def _stream(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        raise ConnectionError("ollama is down")


class FakeRetriever:
    """Returns canned evidence; records calls for assertions."""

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


def make_evidence(
    text: str = "A homeserver stores account data and federates with other homeservers.",
    *,
    title: str = "Homeserver",
    heading_path: list[str] | None = None,
    source_url: str = "https://spec.matrix.org/v1.19/client-server-api/#homeserver",
    score: float = 0.9,
    **kwargs: Any,
) -> EvidenceChunk:
    return EvidenceChunk(
        text=text,
        title=title,
        heading_path=heading_path if heading_path is not None else ["Client-Server API", title],
        source_url=source_url,
        score=score,
        corpus="core",
        **kwargs,
    )


@pytest.fixture
def make_agent_model() -> Callable[..., StructuredFakeChatModel]:
    def _make(
        answers: Iterable[str] | None = None,
        *,
        route_decision: RouteDecision | None = None,
        task_plan: TaskPlan | None = None,
    ) -> StructuredFakeChatModel:
        model = StructuredFakeChatModel(messages=_answer_iter(answers))
        if route_decision is not None:
            model.route_decision = route_decision
        if task_plan is not None:
            model.task_plan = task_plan
        return model

    return _make


@pytest.fixture
def make_raising_model() -> Callable[[], RaisingFakeChatModel]:
    def _make() -> RaisingFakeChatModel:
        return RaisingFakeChatModel(messages=iter([]))

    return _make


@pytest.fixture
def make_fake_retriever() -> Callable[..., FakeRetriever]:
    def _make(
        results: list[EvidenceChunk] | Callable[[str], list[EvidenceChunk]] | None = None,
    ) -> FakeRetriever:
        return FakeRetriever(results)

    return _make


@pytest.fixture
def sample_evidence() -> list[EvidenceChunk]:
    return [make_evidence()]


@pytest.fixture
def evidence_factory() -> Callable[..., EvidenceChunk]:
    return make_evidence


@pytest.fixture
def build_agent_graph(
    make_fake_retriever: Callable[..., FakeRetriever],
) -> Callable[..., CompiledStateGraph]:
    """Compile the agent graph over a fake model and (fake) retriever."""

    def _build(
        model: BaseChatModel,
        *,
        retriever: Any = None,
        checkpointer: Any = None,
        evidence: list[EvidenceChunk] | None = None,
        top_k: int = 5,
        relevance_threshold: float = 0.4,
        max_attempts: int = 2,
    ) -> CompiledStateGraph:
        read_path = retriever or make_fake_retriever(evidence or [])
        subgraph = build_rag_subgraph(
            read_path,
            top_k=top_k,
            relevance_threshold=relevance_threshold,
            max_attempts=max_attempts,
        )
        return build_graph(model, subgraph, checkpointer, relevance_threshold=relevance_threshold)

    return _build
