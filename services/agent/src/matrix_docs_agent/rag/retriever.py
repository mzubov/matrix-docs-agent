"""Chroma-backed retriever — the query-side read path over the built index.

Opens the same persisted store and collection that ``ingestion.index`` writes,
using the shared Ollama embedding model, but without importing the build-time
package (see :mod:`matrix_docs_agent.rag.models`). The ``Retriever`` protocol is
the seam tests inject a fake through.
"""

from __future__ import annotations

import warnings
from typing import Any, Protocol

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.rag.models import ApiFamily, Corpus, EvidenceChunk, SectionKind


class Retriever(Protocol):
    """Similarity search returning citeable evidence chunks with scores."""

    async def search(
        self, query: str, k: int, *, where: dict[str, Any] | None = None
    ) -> list[EvidenceChunk]: ...


def _split_heading_path(value: str | None) -> list[str]:
    """Undo the ``" > "`` breadcrumb join applied at index time."""
    if not value:
        return []
    return [part.strip() for part in value.split(">") if part.strip()]


def _to_evidence(document: Document, score: float) -> EvidenceChunk:
    meta = document.metadata
    heading_path = _split_heading_path(meta.get("heading_path"))
    title = heading_path[-1] if heading_path else str(meta.get("page", "Matrix specification"))
    return EvidenceChunk(
        text=document.page_content,
        title=title,
        heading_path=heading_path,
        source_url=str(meta.get("source_url", "")),
        score=score,
        corpus=meta.get("corpus"),  # type: ignore[arg-type]
        api_family=meta.get("api_family"),  # type: ignore[arg-type]
        kind=meta.get("kind", "prose"),  # type: ignore[arg-type]
        http_method=meta.get("http_method"),
        http_path=meta.get("http_path"),
    )


class ChromaRetriever:
    """Thin async wrapper over a persisted Chroma collection."""

    def __init__(self, store: Chroma) -> None:
        self._store = store

    @classmethod
    def from_settings(cls, settings: AgentSettings) -> ChromaRetriever:
        embeddings = OllamaEmbeddings(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
            num_thread=settings.embedding_num_thread,
        )
        store = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=embeddings,
            persist_directory=settings.chroma_persist_dir,
        )
        return cls(store)

    async def search(
        self, query: str, k: int, *, where: dict[str, Any] | None = None
    ) -> list[EvidenceChunk]:
        with warnings.catch_warnings():
            # Chroma's cosine relevance score is 1 - distance, which is negative
            # for clearly-unrelated passages (e.g. out-of-scope queries). That is
            # exactly the signal grading relies on, so silence the "scores must be
            # between 0 and 1" warning rather than clamp it.
            warnings.filterwarnings("ignore", message="Relevance scores must be between 0 and 1")
            hits = await self._store.asimilarity_search_with_relevance_scores(
                query, k=k, filter=where
            )
        return [_to_evidence(document, score) for document, score in hits]


def build_filter(
    corpus_hint: Corpus | None,
    api_family_hint: ApiFamily | None,
) -> dict[str, Any] | None:
    """Build a Chroma metadata ``where`` filter from the soft routing hints."""
    clauses: list[dict[str, Any]] = []
    if corpus_hint is not None:
        clauses.append({"corpus": corpus_hint})
    if api_family_hint is not None:
        clauses.append({"api_family": api_family_hint})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


# Re-exported so callers can type expected-kind filters without reaching into models.
__all__ = ["ChromaRetriever", "Retriever", "SectionKind", "build_filter"]
