"""Channel-agnostic chat orchestration over the agent graph.

This module is the only place that translates between the shared API contract
(`matrix_agent_api`) and LangChain messages; channels (HTTP now, Matrix later)
talk to `ChatService` in contract terms only.
"""

import time
from collections.abc import AsyncIterator
from typing import Any, cast
from uuid import uuid4

import structlog
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from matrix_agent_api import (
    AgentEvent,
    ChatRequest,
    ChatResponse,
    CitationStatusEvent,
    ErrorEvent,
    ErrorInfo,
    PlanEvent,
    PlanTask,
    RetrievalEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SourceRef,
    StageEvent,
    TokenEvent,
)

log = structlog.get_logger(__name__)

#: The one node whose model tokens are the user-facing answer; other nodes make
#: structured (routing/planning) calls that must not stream as answer text.
_ANSWER_NODE = "synthesize_answer"


class UpstreamLLMError(Exception):
    """The LLM backend failed or was unreachable."""


def _graph_input(request: ChatRequest) -> dict[str, list[HumanMessage]]:
    """Only the new turn — prior history is reloaded from the checkpoint."""
    return {"messages": [HumanMessage(content=request.message)]}


def _config(request: ChatRequest) -> RunnableConfig:
    """Route the run to its conversation's checkpoint thread."""
    return {"configurable": {"thread_id": request.conversation_id}}


def _custom_to_event(run_id: str, payload: dict[str, Any]) -> AgentEvent | None:
    """Map a node's custom stream payload onto a wire event (or drop it)."""
    kind = payload.get("kind")
    if kind == "stage":
        return StageEvent(run_id=run_id, node=payload["node"], status=payload["status"])
    if kind == "plan":
        tasks = [PlanTask(id=t["id"], objective=t["objective"]) for t in payload["tasks"]]
        return PlanEvent(run_id=run_id, tasks=tasks)
    if kind == "retrieval":
        return RetrievalEvent(
            run_id=run_id,
            task_id=payload["task_id"],
            chunk_count=payload["chunk_count"],
            status=payload["status"],
        )
    if kind == "citation_status":
        return CitationStatusEvent(
            run_id=run_id,
            passed=payload["passed"],
            sources=[SourceRef(**s) for s in payload.get("sources", [])],
            warnings=payload.get("warnings", []),
        )
    return None


class ChatService:
    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    async def complete(self, request: ChatRequest) -> ChatResponse:
        run_id = uuid4().hex
        started = time.perf_counter()
        try:
            state = await self._graph.ainvoke(_graph_input(request), config=_config(request))
        except Exception as exc:
            log.exception("run_failed", run_id=run_id)
            raise UpstreamLLMError(str(exc)) from exc
        answer = state.get("answer") or state["messages"][-1].text
        log.info(
            "run_completed",
            run_id=run_id,
            streaming=False,
            conversation_id=request.conversation_id,
            message_chars=len(request.message),
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return ChatResponse(run_id=run_id, answer=answer)

    async def stream(self, request: ChatRequest) -> AsyncIterator[AgentEvent]:
        """Yield `run_started`, workflow-progress events, `token`*, then `run_completed`.

        Progress (`stage`/`plan`/`retrieval`/`citation_status`) comes from nodes'
        custom stream; answer tokens come only from the `synthesize_answer` node.
        Failures surface as a terminal in-band `error` event — the HTTP status is
        already committed once streaming starts, so nothing may raise here.
        """
        run_id = uuid4().hex
        started = time.perf_counter()
        yield RunStartedEvent(run_id=run_id)
        parts: list[str] = []
        final_answer = ""
        try:
            stream = cast(
                "AsyncIterator[tuple[str, Any]]",
                self._graph.astream(
                    _graph_input(request),
                    config=_config(request),
                    stream_mode=["updates", "messages", "custom"],
                ),
            )
            async for mode, data in stream:
                if mode == "messages":
                    chunk, metadata = data
                    if (
                        isinstance(chunk, AIMessageChunk)
                        and chunk.text
                        and metadata.get("langgraph_node") == _ANSWER_NODE
                    ):
                        parts.append(chunk.text)
                        yield TokenEvent(run_id=run_id, text=chunk.text)
                elif mode == "custom":
                    event = _custom_to_event(run_id, data)
                    if event is not None:
                        yield event
                elif mode == "updates":
                    for node_update in data.values():
                        if isinstance(node_update, dict) and node_update.get("answer"):
                            final_answer = node_update["answer"]
        except Exception:
            log.exception("run_failed", run_id=run_id)
            yield ErrorEvent(
                run_id=run_id,
                error=ErrorInfo(code="upstream_error", message="LLM backend failed"),
            )
            return
        answer = "".join(parts) or final_answer
        log.info(
            "run_completed",
            run_id=run_id,
            streaming=True,
            conversation_id=request.conversation_id,
            message_chars=len(request.message),
            answer_chars=len(answer),
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        yield RunCompletedEvent(run_id=run_id, answer=answer)
