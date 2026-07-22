"""Load and type the golden evaluation set (``data/questions.yaml``).

The YAML is the source of truth for both evaluations. Each case carries a
``router`` block (expected intent + hints) and a ``retrieval`` block; only cases
with ``retrieval.evaluate: true`` have ``gold_evidence`` and are scored for
retrieval. The router block is scored for every case.

The literal sets (``intent``, ``corpus_hint``, ``api_family_hint``) are reused from
the agent so the golden set stays in lock-step with what the router can actually
emit — a typo in the YAML fails validation here rather than silently mis-scoring.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from matrix_docs_agent.rag.models import ApiFamily, Corpus
from matrix_docs_agent.agent.schemas import RouteIntent

#: Repo-root-relative default location of the golden set. Kept under ``data/``
#: alongside the ingestion manifest (``data/sources.yaml``) so the ``evals/`` package
#: holds only Python, not data.
DEFAULT_DATASET_PATH = Path("data/questions.yaml")

#: Sentinel used in the YAML when the router must return *some* non-empty
#: clarification question (the exact wording is not asserted).
CLARIFICATION_REQUIRED = "required_non_empty"


class RouterExpectation(BaseModel):
    """Expected ``RouteDecision`` fields for a case (ground truth)."""

    intent: RouteIntent
    needs_clarification: bool = False
    #: Either ``None`` or the ``required_non_empty`` sentinel (never exact text).
    clarification_question: str | None = None
    corpus_hint: Corpus | None = None
    api_family_hint: ApiFamily | None = None


class GoldEvidence(BaseModel):
    """One expected evidence section for a retrieval case.

    Matching keys on the spec ``path`` (the URL path after the version segment)
    plus a ``section_contains`` substring of the retrieved heading breadcrumb.
    ``required_facts`` drive the deterministic keyword-overlap proxy only.
    """

    path: str
    section_contains: str
    required_facts: list[str] = Field(default_factory=list)


class RetrievalExpectation(BaseModel):
    """The ``retrieval`` block: whether to score retrieval, and against what."""

    evaluate: bool = False
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)


class EvalCase(BaseModel):
    """A single golden case: a question with router + retrieval expectations."""

    id: str
    question: str
    router: RouterExpectation
    retrieval: RetrievalExpectation = Field(default_factory=RetrievalExpectation)

    @property
    def evaluate_retrieval(self) -> bool:
        return self.retrieval.evaluate


class Dataset(BaseModel):
    """The parsed golden set."""

    version: int
    spec_version: str
    cases: list[EvalCase]


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> Dataset:
    """Parse and validate the golden set at ``path``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Dataset.model_validate(raw)


def all_cases(path: Path = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    """Every case (router evaluation runs over all of them)."""
    return load_dataset(path).cases


def retrieval_cases(path: Path = DEFAULT_DATASET_PATH) -> list[EvalCase]:
    """Only the cases flagged for retrieval evaluation."""
    return [case for case in load_dataset(path).cases if case.evaluate_retrieval]
