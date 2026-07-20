"""Channel-agnostic chat orchestration over the agent graph.

This module is the only place that translates between the shared API contract
(`matrix_agent_api`) and LangChain messages; channels (HTTP now, Matrix later)
talk to `ChatService` in contract terms only.
"""

import time
from collections.abc import AsyncIterator
from uuid import uuid4

import structlog
from langchain_core.messages import AIMessage, AIMessageChunk, AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from matrix_agent_api import (
    AgentEvent,
    ChatRequest,
    ChatResponse,
    ErrorEvent,
    ErrorInfo,
    RunCompletedEvent,
    RunStartedEvent,
    TokenEvent,
)

log = structlog.get_logger(__name__)


class UpstreamLLMError(Exception):
    """The LLM backend failed or was unreachable."""


def _to_messages(request: ChatRequest) -> list[AnyMessage]:
    messages: list[AnyMessage] = []
    for turn in request.history:
        if turn.role == "user":
            messages.append(HumanMessage(content=turn.content))
        else:
            messages.append(AIMessage(content=turn.content))
    messages.append(HumanMessage(content=request.message))
    return messages


class ChatService:
    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    async def complete(self, request: ChatRequest) -> ChatResponse:
        run_id = uuid4().hex
        started = time.perf_counter()
        try:
            state = await self._graph.ainvoke({"messages": _to_messages(request)})
        except Exception as exc:
            log.exception("run_failed", run_id=run_id)
            raise UpstreamLLMError(str(exc)) from exc
        answer = state["messages"][-1].text
        log.info(
            "run_completed",
            run_id=run_id,
            streaming=False,
            history_len=len(request.history),
            message_chars=len(request.message),
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return ChatResponse(run_id=run_id, answer=answer)

    async def stream(self, request: ChatRequest) -> AsyncIterator[AgentEvent]:
        """Yield `run_started`, `token`*, then a terminal `run_completed`.

        Failures surface as a terminal in-band `error` event — the HTTP status
        is already committed once streaming starts, so nothing may raise here.
        """
        run_id = uuid4().hex
        started = time.perf_counter()
        yield RunStartedEvent(run_id=run_id)
        parts: list[str] = []
        try:
            async for chunk, _metadata in self._graph.astream(
                {"messages": _to_messages(request)}, stream_mode="messages"
            ):
                if isinstance(chunk, AIMessageChunk) and chunk.text:
                    parts.append(chunk.text)
                    yield TokenEvent(run_id=run_id, text=chunk.text)
        except Exception:
            log.exception("run_failed", run_id=run_id)
            yield ErrorEvent(
                run_id=run_id,
                error=ErrorInfo(code="upstream_error", message="LLM backend failed"),
            )
            return
        log.info(
            "run_completed",
            run_id=run_id,
            streaming=True,
            history_len=len(request.history),
            message_chars=len(request.message),
            answer_chars=sum(len(p) for p in parts),
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        yield RunCompletedEvent(run_id=run_id, answer="".join(parts))
