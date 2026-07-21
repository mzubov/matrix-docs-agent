"""The agentic RAG workflow graph.

Core spine (each turn):

    route_request        classify intent + soft retrieval hints (LLM, structured)
      ├─ clarify         ask one clarifying question, then stop
      ├─ synthesize      conversation / out-of-scope: answer without retrieval
      └─ decompose_request   split into independent retrieval subtasks (LLM)
            │  Send fan-out
            ▼
          rag_worker × N   run the RAG subgraph per subtask (parallel superstep)
            │  fan-in
            ▼
          assess_evidence  deterministic complete / partial / insufficient verdict
            ▼
          synthesize_answer  stream Markdown with [E#] citations (LLM)
            ▼
          verify_citations   deterministic citation-integrity check

Conversation memory is persisted per `thread_id` by the injected checkpointer, so
each turn is invoked with only the new message and `messages` accumulates across
turns. Per-turn scratch (`evidence`, assessments) must NOT accumulate that way, so
those channels use the `reset_add` reducer and `route_request` clears them at the
start of every turn.

The RAG subgraph is injected (see `build_rag_subgraph`) and does not count toward
the node budget.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from matrix_docs_agent.agent.assessment import assess_evidence
from matrix_docs_agent.agent.planning import decompose
from matrix_docs_agent.agent.routing import classify_route
from matrix_docs_agent.agent.schemas import (
    CitationCheck,
    EvidenceAssessment,
    RagTask,
    RouteDecision,
    TaskPlan,
)
from matrix_docs_agent.agent.synthesis import (
    assign_evidence_ids,
    build_synthesis_messages,
    sources_from_evidence,
)
from matrix_docs_agent.agent.verification import verify_citations
from matrix_docs_agent.rag.models import EvidenceChunk, RagQuery, RetrievalAssessment


def reset_add(existing: list[Any] | None, incoming: list[Any] | None) -> list[Any]:
    """List reducer where ``None`` clears the channel and a list appends.

    `route_request` sends ``None`` at the start of a turn to drop the previous
    turn's evidence; parallel `rag_worker`s send lists that accumulate (fan-in).
    """
    if incoming is None:
        return []
    return [*(existing or []), *incoming]


class AgentState(TypedDict):
    """Graph state. Only ``messages`` is supplied per turn; the rest are produced
    by nodes and read back with ``.get`` (absent until their node runs)."""

    messages: Annotated[list[AnyMessage], add_messages]
    route_decision: RouteDecision | None
    task_plan: TaskPlan | None
    evidence: Annotated[list[EvidenceChunk], reset_add]
    retrieval_assessments: Annotated[list[RetrievalAssessment], reset_add]
    evidence_assessment: EvidenceAssessment | None
    answer_evidence: list[EvidenceChunk] | None
    answer: str | None
    citation_check: CitationCheck | None


class _WorkerInput(TypedDict):
    """The per-subtask payload dispatched to `rag_worker` via `Send`."""

    task: RagTask


def _stage(node: str, status: str) -> None:
    get_stream_writer()({"kind": "stage", "node": node, "status": status})


def _synthesis_guidance(state: AgentState) -> str:
    route = state.get("route_decision")
    if route is not None and route.intent == "out_of_scope":
        return (
            "This question is outside the Matrix protocol. Politely say it is out of scope; "
            "do not cite evidence."
        )
    if route is not None and route.intent == "conversation":
        return "Respond conversationally and briefly. No citations are needed."
    verdict = state.get("evidence_assessment")
    if verdict is None:
        return "Answer the question using the supplied evidence, citing each claim."
    if verdict.status == "insufficient":
        return (
            "The indexed Matrix specification does not contain enough information to answer "
            "this question. Say so plainly and do not answer from memory."
        )
    if verdict.status == "partial":
        return (
            "Answer only the parts supported by the evidence, and explicitly state which part "
            "of the question the specification does not cover."
        )
    return "Answer the question thoroughly using the evidence, citing each factual claim."


def build_graph(
    model: BaseChatModel,
    rag_subgraph: CompiledStateGraph,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    relevance_threshold: float = 0.3,
) -> CompiledStateGraph:
    """Compile the agentic RAG graph with an injected model and RAG subgraph."""

    async def route_request(state: AgentState) -> dict[str, Any]:
        _stage("route_request", "started")
        decision = await classify_route(model, state["messages"])
        _stage("route_request", "completed")
        # Overwrite this turn's decision and clear all per-turn scratch.
        return {
            "route_decision": decision,
            "task_plan": None,
            "evidence": None,
            "retrieval_assessments": None,
            "evidence_assessment": None,
            "answer_evidence": None,
            "answer": None,
            "citation_check": None,
        }

    def route_next(state: AgentState) -> str:
        decision = state.get("route_decision")
        if (
            decision is not None
            and decision.needs_clarification
            and decision.clarification_question
        ):
            return "clarify"
        if decision is not None and decision.intent in ("conversation", "out_of_scope"):
            return "synthesize_answer"
        return "decompose_request"

    async def clarify(state: AgentState) -> dict[str, Any]:
        _stage("clarify", "started")
        decision = state.get("route_decision")
        text = (
            decision.clarification_question
            if decision is not None and decision.clarification_question
            else "Could you clarify your question?"
        )
        _stage("clarify", "completed")
        return {"messages": [AIMessage(content=text)], "answer": text}

    async def decompose_request(state: AgentState) -> dict[str, Any]:
        _stage("decompose_request", "started")
        decision = state.get("route_decision") or RouteDecision(intent="matrix_question")
        plan = await decompose(model, decision, state["messages"])
        if not plan.tasks:
            # Fall back to a single whole-question task so retrieval always runs.
            question = state["messages"][-1].text if state["messages"] else ""
            plan = TaskPlan(tasks=[RagTask(id="t1", objective=question)])
        get_stream_writer()(
            {
                "kind": "plan",
                "tasks": [{"id": t.id, "objective": t.objective} for t in plan.tasks],
            }
        )
        _stage("decompose_request", "completed")
        return {"task_plan": plan}

    def dispatch_tasks(state: AgentState) -> list[Send]:
        plan = state.get("task_plan")
        tasks = plan.tasks if plan is not None else []
        return [Send("rag_worker", {"task": task}) for task in tasks]

    async def rag_worker(state: _WorkerInput) -> dict[str, Any]:
        task = state["task"]
        query = RagQuery(
            task_id=task.id,
            objective=task.objective,
            corpus_hint=task.corpus_hint,
            api_family_hint=task.api_family_hint,
            expected_kind=task.expected_kind,
        )
        result = await rag_subgraph.ainvoke({"query": query})
        candidates: list[EvidenceChunk] = result.get("candidates", [])
        assessment: RetrievalAssessment = result["assessment"]
        relevant = [c for c in candidates if (c.score or 0.0) >= relevance_threshold]
        get_stream_writer()(
            {
                "kind": "retrieval",
                "task_id": task.id,
                "chunk_count": len(relevant),
                "status": assessment.status,
            }
        )
        return {"evidence": relevant, "retrieval_assessments": [assessment]}

    async def assess_evidence_node(state: AgentState) -> dict[str, Any]:
        _stage("assess_evidence", "started")
        plan = state.get("task_plan") or TaskPlan()
        verdict = assess_evidence(plan, state.get("retrieval_assessments") or [])
        _stage("assess_evidence", "completed")
        return {"evidence_assessment": verdict}

    async def synthesize_answer(state: AgentState) -> dict[str, Any]:
        _stage("synthesize_answer", "started")
        evidence = assign_evidence_ids(state.get("evidence") or [])
        messages = build_synthesis_messages(
            state["messages"], evidence, guidance=_synthesis_guidance(state)
        )
        response = await model.ainvoke(messages)
        _stage("synthesize_answer", "completed")
        return {
            "messages": [response],
            "answer": response.text,
            "answer_evidence": evidence,
        }

    async def verify_citations_node(state: AgentState) -> dict[str, Any]:
        _stage("verify_citations", "started")
        answer = state.get("answer") or ""
        evidence = state.get("answer_evidence") or []
        check = verify_citations(answer, evidence)
        cited = [c for c in evidence if c.evidence_id not in check.unused_evidence_ids]
        get_stream_writer()(
            {
                "kind": "citation_status",
                "passed": check.passed,
                "sources": [s.model_dump() for s in sources_from_evidence(cited)],
                "warnings": check.warnings,
            }
        )
        _stage("verify_citations", "completed")
        return {"citation_check": check}

    builder = StateGraph(AgentState)
    builder.add_node("route_request", route_request)
    builder.add_node("clarify", clarify)
    builder.add_node("decompose_request", decompose_request)
    builder.add_node("rag_worker", rag_worker)
    builder.add_node("assess_evidence", assess_evidence_node)
    builder.add_node("synthesize_answer", synthesize_answer)
    builder.add_node("verify_citations", verify_citations_node)

    builder.add_edge(START, "route_request")
    builder.add_conditional_edges(
        "route_request",
        route_next,
        ["clarify", "synthesize_answer", "decompose_request"],
    )
    builder.add_conditional_edges("decompose_request", dispatch_tasks, ["rag_worker"])
    builder.add_edge("rag_worker", "assess_evidence")
    builder.add_edge("assess_evidence", "synthesize_answer")
    builder.add_edge("synthesize_answer", "verify_citations")
    builder.add_edge("verify_citations", END)
    builder.add_edge("clarify", END)

    return builder.compile(checkpointer=checkpointer)
