"""The dedicated, modular RAG subgraph.

A compiled graph invoked once per retrieval subtask by the parent workflow. It
is deliberately self-contained: ``retrieve -> grade``, with a single bounded
corrective attempt that broadens the query (drops the soft metadata filters and
raises ``k``) when the first pass is weak or missing. It does not count toward
the parent graph's node budget.

The retriever is injected so tests can drive the subgraph without a live index,
mirroring the ``build_graph(model, ...)`` injection style elsewhere.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from matrix_docs_agent.rag.grading import grade
from matrix_docs_agent.rag.models import RagSubgraphState
from matrix_docs_agent.rag.retriever import Retriever, build_filter


def build_rag_subgraph(
    retriever: Retriever,
    *,
    top_k: int,
    relevance_threshold: float,
    max_attempts: int,
) -> CompiledStateGraph:
    async def retrieve(state: RagSubgraphState) -> dict[str, object]:
        query = state["query"]
        attempt = (state.get("attempt") or 0) + 1
        broaden = attempt > 1
        # Second pass: drop soft filters and widen the candidate window.
        k = top_k * 2 if broaden else top_k
        where = None if broaden else build_filter(query.corpus_hint, query.api_family_hint)
        candidates = await retriever.search(query.objective, k, where=where)
        tagged = [c.model_copy(update={"task_id": query.task_id}) for c in candidates]
        return {"candidates": tagged, "attempt": attempt}

    async def grade_node(state: RagSubgraphState) -> dict[str, object]:
        query = state["query"]
        assessment = grade(
            query.task_id,
            state.get("candidates", []),
            relevance_threshold=relevance_threshold,
            expected_kind=query.expected_kind,
        )
        return {"assessment": assessment}

    def should_retry(state: RagSubgraphState) -> str:
        assessment = state.get("assessment")
        if assessment is not None and assessment.status == "strong":
            return END
        if (state.get("attempt") or 0) >= max_attempts:
            return END
        return "retrieve"

    builder = StateGraph(RagSubgraphState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade", grade_node)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", should_retry, {"retrieve": "retrieve", END: END})
    return builder.compile()
