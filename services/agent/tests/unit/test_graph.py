"""The agentic RAG graph: routing, decomposition, fan-in, and per-turn reset."""

from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

from matrix_docs_agent.agent.schemas import RagTask, RouteDecision, TaskPlan
from matrix_docs_agent.rag.models import EvidenceChunk


async def _invoke(graph: CompiledStateGraph, text: str, thread: str = "t1") -> dict[str, Any]:
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}},
    )


async def test_matrix_question_runs_full_spine(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list[EvidenceChunk],
) -> None:
    graph = build_agent_graph(make_agent_model(["A homeserver. [E1]"]), evidence=sample_evidence)
    state = await _invoke(graph, "What is a homeserver?")

    assert state["route_decision"].intent == "matrix_question"
    assert state["evidence_assessment"].status == "complete"
    assert [e.evidence_id for e in state["answer_evidence"]] == ["E1"]
    assert state["citation_check"].passed is True
    assert isinstance(state["messages"][-1], AIMessage)
    assert state["answer"] == "A homeserver. [E1]"


async def test_conversation_intent_skips_retrieval(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
) -> None:
    model = make_agent_model(["Hi there!"], route_decision=RouteDecision(intent="conversation"))
    graph = build_agent_graph(model, evidence=[])
    state = await _invoke(graph, "hello")

    assert state["answer"] == "Hi there!"
    assert state.get("task_plan") is None
    assert state.get("evidence") == []


async def test_clarify_path_asks_and_stops(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
) -> None:
    decision = RouteDecision(
        intent="matrix_question",
        needs_clarification=True,
        clarification_question="Which API family?",
    )
    graph = build_agent_graph(make_agent_model(route_decision=decision), evidence=[])
    state = await _invoke(graph, "tell me about it")

    assert state["answer"] == "Which API family?"
    # Verification never runs on the clarify branch.
    assert state.get("citation_check") is None


async def test_compound_plan_fans_out_and_collects(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    evidence_factory: Callable[..., EvidenceChunk],
    make_fake_retriever: Callable[..., object],
) -> None:
    plan = TaskPlan(tasks=[RagTask(id="a", objective="join"), RagTask(id="b", objective="encrypt")])
    model = make_agent_model(["Joined and encrypted. [E1][E2]"], task_plan=plan)

    def results(query: str) -> list[EvidenceChunk]:
        return [evidence_factory(f"about {query}", title=query, source_url=f"https://s/{query}")]

    graph = build_agent_graph(model, retriever=make_fake_retriever(results))
    state = await _invoke(graph, "join an encrypted room")

    assert len(state["evidence"]) == 2
    assert {a.task_id for a in state["retrieval_assessments"]} == {"a", "b"}
    assert state["evidence_assessment"].status == "complete"


async def test_missing_evidence_yields_insufficient(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
) -> None:
    graph = build_agent_graph(make_agent_model(["Not covered."]), evidence=[])
    state = await _invoke(graph, "How do I configure Synapse workers?")

    assert state["evidence_assessment"].status == "insufficient"
    assert state["answer"] == "Not covered."


async def test_empty_plan_falls_back_to_single_task(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list[EvidenceChunk],
) -> None:
    model = make_agent_model(["Answer. [E1]"], task_plan=TaskPlan(tasks=[]))
    graph = build_agent_graph(model, evidence=sample_evidence)
    state = await _invoke(graph, "What is a room?")

    assert state["task_plan"].tasks  # a fallback whole-question task was created
    assert state["evidence_assessment"].status == "complete"


async def test_scratch_resets_between_turns(
    make_agent_model: Callable[..., BaseChatModel],
    build_agent_graph: Callable[..., CompiledStateGraph],
    sample_evidence: list[EvidenceChunk],
) -> None:
    graph = build_agent_graph(
        make_agent_model(["one [E1]", "two [E1]"]),
        checkpointer=MemorySaver(),
        evidence=sample_evidence,
    )
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

    await graph.ainvoke({"messages": [HumanMessage(content="first")]}, config=config)
    state = await graph.ainvoke({"messages": [HumanMessage(content="second")]}, config=config)

    # Evidence is per-turn: it does not accumulate across turns like messages do.
    assert len(state["evidence"]) == 1
    assert len(state["messages"]) == 4
