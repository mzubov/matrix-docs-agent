"""Retrieval-subgraph evaluation over the golden set.

Retrieval quality is bound to the embedding model and the built index, not the
generation model, so there is no model sweep here — instead we sweep the two knobs
that actually move retrieval: ``top_k`` and the relevance ``threshold`` (plus a
with/without soft-hints comparison). For each configuration and each retrieval case
we compute section-level IR metrics (hit@k, recall@k, precision@k, MRR) by matching
retrieved chunks against the case's ``gold_evidence`` (path + section), and a
deterministic ``required_facts`` keyword-overlap proxy over the matched evidence.

Separately, we run the real compiled RAG subgraph once per case at default settings
to record the agent's own ``strong/weak/missing`` grade and whether its corrective
retry fired — connecting raw retrieval quality to the behaviour the agent sees.

The retriever and subgraph are injected, so the scoring is unit-tested with a canned
fake retriever and no index/Ollama.
"""

from __future__ import annotations

from collections.abc import Sequence

from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from matrix_docs_agent.rag.models import EvidenceChunk, RagQuery
from matrix_docs_agent.rag.retriever import Retriever, build_filter
from matrix_docs_agent.rag.subgraph import build_rag_subgraph

from evals.dataset import EvalCase
from evals.matching import chunk_matches_gold, required_facts_overlap
from evals.metrics import hit_at_k, mean, mrr, precision_at_k, recall_at_k


class RetrievalConfig(BaseModel):
    """One retrieval configuration to score the whole set under."""

    label: str
    top_k: int
    threshold: float
    use_hints: bool = True


#: The sweep reported by default: k ∈ {3,5,10} at the calibrated 0.3 threshold, a
#: threshold-sensitivity band at k=5, and a no-hints ablation against the k=5 baseline.
DEFAULT_CONFIGS: list[RetrievalConfig] = [
    RetrievalConfig(label="k=3", top_k=3, threshold=0.3),
    RetrievalConfig(label="k=5 (baseline)", top_k=5, threshold=0.3),
    RetrievalConfig(label="k=10", top_k=10, threshold=0.3),
    RetrievalConfig(label="k=5 · threshold=0.2", top_k=5, threshold=0.2),
    RetrievalConfig(label="k=5 · threshold=0.4", top_k=5, threshold=0.4),
    RetrievalConfig(label="k=5 · threshold=0.5", top_k=5, threshold=0.5),
    RetrievalConfig(label="k=5 · no hints", top_k=5, threshold=0.3, use_hints=False),
]


class RetrievedChunkView(BaseModel):
    """Compact, serialisable view of one retrieved chunk (for artifacts)."""

    title: str
    heading_path: list[str]
    source_url: str
    score: float | None
    relevant: bool


class RetrievalCaseResult(BaseModel):
    """Scored retrieval for one case under one configuration."""

    case_id: str
    question: str
    hit: float
    recall: float
    precision: float
    mrr: float
    facts_overlap: float
    retrieved: list[RetrievedChunkView] = Field(default_factory=list)


class RetrievalConfigResult(BaseModel):
    """Aggregated retrieval metrics for one configuration over all cases."""

    label: str
    top_k: int
    threshold: float
    use_hints: bool
    cases: list[RetrievalCaseResult] = Field(default_factory=list)
    mean_hit: float = 0.0
    mean_recall: float = 0.0
    mean_precision: float = 0.0
    mean_mrr: float = 0.0
    mean_facts_overlap: float = 0.0


class SubgraphCaseResult(BaseModel):
    """The real RAG subgraph's verdict for one case at default settings."""

    case_id: str
    status: str
    attempts: int
    relevant_chunk_count: int


def _facts_overlap_for_case(case: EvalCase, relevant: Sequence[EvidenceChunk]) -> float:
    """Mean keyword-overlap of each gold entry's required facts vs matched evidence."""
    gold = case.retrieval.gold_evidence
    if not gold:
        return 0.0
    per_gold: list[float] = []
    for entry in gold:
        matched_text = "\n".join(c.text for c in relevant if chunk_matches_gold(c, entry))
        per_gold.append(required_facts_overlap(matched_text, entry.required_facts))
    return mean(per_gold)


async def run_retrieval_case(
    retriever: Retriever, case: EvalCase, config: RetrievalConfig
) -> RetrievalCaseResult:
    """Retrieve for one case under ``config`` and score it against gold evidence."""
    hints = case.router
    where = build_filter(hints.corpus_hint, hints.api_family_hint) if config.use_hints else None
    candidates = await retriever.search(case.question, config.top_k, where=where)
    # Reproduce the agent's relevance filter: only chunks clearing the threshold count.
    ranked = [c for c in candidates if (c.score or 0.0) >= config.threshold]
    gold = case.retrieval.gold_evidence
    k = config.top_k
    relevant_flags = [any(chunk_matches_gold(c, g) for g in gold) for c in ranked]
    return RetrievalCaseResult(
        case_id=case.id,
        question=case.question,
        hit=hit_at_k(ranked, gold, k),
        recall=recall_at_k(ranked, gold, k),
        precision=precision_at_k(ranked, gold, k),
        mrr=mrr(ranked, gold),
        facts_overlap=_facts_overlap_for_case(case, ranked),
        retrieved=[
            RetrievedChunkView(
                title=c.title,
                heading_path=c.heading_path,
                source_url=c.source_url,
                score=c.score,
                relevant=flag,
            )
            for c, flag in zip(ranked, relevant_flags, strict=True)
        ],
    )


async def evaluate_config(
    retriever: Retriever, cases: Sequence[EvalCase], config: RetrievalConfig
) -> RetrievalConfigResult:
    """Score every case under one configuration and aggregate the means."""
    case_results = [await run_retrieval_case(retriever, case, config) for case in cases]
    return RetrievalConfigResult(
        label=config.label,
        top_k=config.top_k,
        threshold=config.threshold,
        use_hints=config.use_hints,
        cases=case_results,
        mean_hit=mean([r.hit for r in case_results]),
        mean_recall=mean([r.recall for r in case_results]),
        mean_precision=mean([r.precision for r in case_results]),
        mean_mrr=mean([r.mrr for r in case_results]),
        mean_facts_overlap=mean([r.facts_overlap for r in case_results]),
    )


async def sweep_retrieval(
    retriever: Retriever,
    cases: Sequence[EvalCase],
    *,
    configs: Sequence[RetrievalConfig] = tuple(DEFAULT_CONFIGS),
) -> list[RetrievalConfigResult]:
    """Run the retrieval evaluation across every configuration."""
    return [await evaluate_config(retriever, cases, config) for config in configs]


async def run_subgraph_case(subgraph: CompiledStateGraph, case: EvalCase) -> SubgraphCaseResult:
    """Invoke the real RAG subgraph for one case and record its grade."""
    hints = case.router
    query = RagQuery(
        task_id=case.id,
        objective=case.question,
        corpus_hint=hints.corpus_hint,
        api_family_hint=hints.api_family_hint,
    )
    result = await subgraph.ainvoke({"query": query})
    assessment = result["assessment"]
    return SubgraphCaseResult(
        case_id=case.id,
        status=assessment.status,
        attempts=int(result.get("attempt") or 0),
        relevant_chunk_count=assessment.relevant_chunk_count,
    )


async def evaluate_subgraph(
    retriever: Retriever,
    cases: Sequence[EvalCase],
    *,
    top_k: int,
    relevance_threshold: float,
    max_attempts: int,
) -> list[SubgraphCaseResult]:
    """Run every case through a freshly compiled RAG subgraph at default settings."""
    subgraph = build_rag_subgraph(
        retriever,
        top_k=top_k,
        relevance_threshold=relevance_threshold,
        max_attempts=max_attempts,
    )
    return [await run_subgraph_case(subgraph, case) for case in cases]
