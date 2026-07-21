"""Structured schemas exchanged between the workflow nodes.

Split from the wire contract (`matrix_agent_api`): these are the agent's internal
decision/plan/assessment records. The retrieval-domain literals and evidence
models are reused from :mod:`matrix_docs_agent.rag`.
"""

from typing import Literal

from pydantic import BaseModel, Field

from matrix_docs_agent.rag.models import ApiFamily, Corpus, SectionKind

#: What the user's turn is asking for. Only `matrix_question` /
#: `homeserver_inspection` / `live_api_request` proceed to retrieval; the live
#: paths currently answer from documentation (the live-request tool branch is a
#: follow-up). Whether the spec actually *covers* the question is decided after
#: retrieval, never here.
RouteIntent = Literal[
    "matrix_question",
    "homeserver_inspection",
    "live_api_request",
    "conversation",
    "out_of_scope",
]


class RouteDecision(BaseModel):
    """Output of `route_request` (LLM structured call)."""

    intent: RouteIntent
    needs_clarification: bool = False
    clarification_question: str | None = None
    corpus_hint: Corpus | None = None
    api_family_hint: ApiFamily | None = None


class RagTask(BaseModel):
    """One independently retrievable subtask produced by `decompose_request`."""

    id: str
    objective: str
    required: bool = True
    corpus_hint: Corpus | None = None
    api_family_hint: ApiFamily | None = None
    expected_kind: SectionKind | None = None


class TaskPlan(BaseModel):
    """The subtask decomposition for a turn (structured LLM output)."""

    tasks: list[RagTask] = Field(default_factory=list)


class EvidenceAssessment(BaseModel):
    """Whole-request judgement after all subtasks have retrieved evidence."""

    status: Literal["complete", "partial", "insufficient"]
    missing_task_ids: list[str] = Field(default_factory=list)
    weak_task_ids: list[str] = Field(default_factory=list)


class CitationCheck(BaseModel):
    """Deterministic integrity check of the synthesized answer's citations."""

    passed: bool
    unknown_ids: list[str] = Field(default_factory=list)
    unused_evidence_ids: list[str] = Field(default_factory=list)
    uncited_factual_paragraphs: list[int] = Field(default_factory=list)
    malformed_citations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
