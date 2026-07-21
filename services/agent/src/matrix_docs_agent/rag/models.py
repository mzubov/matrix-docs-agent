"""Domain models for the query-side RAG subsystem.

These mirror the retrieval-relevant subset of ``ingestion.models`` (the build-time
package that produced the index) but are re-declared here so the deployed agent
service carries no dependency on the ingestion pipeline. The ``Literal`` sets must
stay in sync with ``ingestion/models.py``, which remains the source of truth.
"""

from typing import Literal, TypedDict

from pydantic import BaseModel, Field

#: Retrieval corpora the Matrix spec is partitioned into (see ingestion.models).
Corpus = Literal["core", "room_versions", "cryptography"]

#: Matrix API family a document belongs to, when applicable.
ApiFamily = Literal[
    "client-server",
    "server-server",
    "application-service",
    "identity-service",
    "push-gateway",
]

#: What a retrieved section represents; ``endpoint`` metadata is strong evidence.
SectionKind = Literal["prose", "endpoint", "event"]

#: Per-subtask retrieval outcome used for routing (never shown verbatim to users).
AssessmentStatus = Literal["strong", "weak", "missing"]


class EvidenceChunk(BaseModel):
    """A retrieved specification chunk plus the metadata needed to cite it.

    ``evidence_id`` is assigned turn-locally (``E1``, ``E2`` …) just before
    synthesis; the retriever leaves it blank.
    """

    evidence_id: str = ""
    task_id: str = ""
    text: str
    title: str
    heading_path: list[str] = Field(default_factory=list)
    source_url: str
    score: float | None = None
    corpus: Corpus | None = None
    api_family: ApiFamily | None = None
    kind: SectionKind = "prose"
    http_method: str | None = None
    http_path: str | None = None


class RetrievalAssessment(BaseModel):
    """Deterministic judgement of whether a subtask found usable evidence."""

    task_id: str
    status: AssessmentStatus
    top_score: float | None = None
    relevant_chunk_count: int = 0
    distinct_section_count: int = 0
    duplicate_ratio: float = 0.0
    reason: str = ""


class RagQuery(BaseModel):
    """A single retrieval subtask handed to the RAG subgraph."""

    task_id: str
    objective: str
    corpus_hint: Corpus | None = None
    api_family_hint: ApiFamily | None = None
    expected_kind: SectionKind | None = None


class RagSubgraphState(TypedDict):
    """State of one RAG subgraph run (per subtask, independent of the parent).

    Only ``query`` is supplied at invocation; the rest are produced by the nodes
    and read back with ``.get`` (they are absent on the first superstep).
    """

    query: RagQuery
    attempt: int
    candidates: list[EvidenceChunk]
    assessment: RetrievalAssessment
