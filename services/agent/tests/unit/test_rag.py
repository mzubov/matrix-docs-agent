"""RAG subsystem: grading rules, subgraph retry/broaden, retriever mapping."""

from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document

from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.rag import retriever as retriever_module
from matrix_docs_agent.rag.grading import grade
from matrix_docs_agent.rag.models import EvidenceChunk, RagQuery, SectionKind
from matrix_docs_agent.rag.retriever import ChromaRetriever, _to_evidence, build_filter
from matrix_docs_agent.rag.subgraph import build_rag_subgraph


def _chunk(
    score: float, *, section: str = "S", kind: SectionKind = "prose", url: str = "u"
) -> EvidenceChunk:
    return EvidenceChunk(
        text="t", title=section, heading_path=[section], source_url=url, score=score, kind=kind
    )


# --- grading -----------------------------------------------------------------


def test_grade_missing_when_all_below_threshold() -> None:
    result = grade("t1", [_chunk(0.1), _chunk(0.2)], relevance_threshold=0.4)
    assert result.status == "missing"
    assert result.relevant_chunk_count == 0
    assert result.top_score == 0.1


def test_grade_strong_when_relevant_chunk_present() -> None:
    result = grade("t1", [_chunk(0.9), _chunk(0.1)], relevance_threshold=0.4)
    assert result.status == "strong"
    assert result.relevant_chunk_count == 1
    assert result.distinct_section_count == 1


def test_grade_weak_when_expected_kind_missing() -> None:
    result = grade(
        "t1", [_chunk(0.9, kind="prose")], relevance_threshold=0.4, expected_kind="endpoint"
    )
    assert result.status == "weak"


def test_grade_strong_when_expected_kind_matches() -> None:
    result = grade(
        "t1", [_chunk(0.9, kind="endpoint")], relevance_threshold=0.4, expected_kind="endpoint"
    )
    assert result.status == "strong"


def test_grade_duplicate_ratio() -> None:
    # Two relevant chunks from the same section -> half are duplicates.
    result = grade(
        "t1",
        [_chunk(0.9, section="A", url="a"), _chunk(0.8, section="A", url="a")],
        relevance_threshold=0.4,
    )
    assert result.distinct_section_count == 1
    assert result.duplicate_ratio == 0.5


# --- subgraph ----------------------------------------------------------------


class _AttemptRetriever:
    """Returns different candidates per attempt to exercise corrective broadening."""

    def __init__(self, per_attempt: list[list[EvidenceChunk]]) -> None:
        self._per_attempt = per_attempt
        self.calls: list[tuple[str, int, dict[str, Any] | None]] = []

    async def search(
        self, query: str, k: int, *, where: dict[str, Any] | None = None
    ) -> list[EvidenceChunk]:
        index = min(len(self.calls), len(self._per_attempt) - 1)
        self.calls.append((query, k, where))
        return list(self._per_attempt[index])[:k]


async def test_subgraph_strong_first_attempt_does_not_broaden() -> None:
    retriever = _AttemptRetriever([[_chunk(0.9)]])
    graph = build_rag_subgraph(retriever, top_k=5, relevance_threshold=0.4, max_attempts=2)
    result = await graph.ainvoke(
        {"query": RagQuery(task_id="t1", objective="q", corpus_hint="core")}
    )

    assert result["assessment"].status == "strong"
    assert len(retriever.calls) == 1
    # First pass applies the soft filter derived from the hint.
    assert retriever.calls[0][2] == {"corpus": "core"}


async def test_subgraph_broadens_on_weak_then_succeeds() -> None:
    retriever = _AttemptRetriever([[_chunk(0.1)], [_chunk(0.95)]])
    graph = build_rag_subgraph(retriever, top_k=5, relevance_threshold=0.4, max_attempts=2)
    result = await graph.ainvoke(
        {"query": RagQuery(task_id="t1", objective="q", corpus_hint="core")}
    )

    assert result["assessment"].status == "strong"
    assert len(retriever.calls) == 2
    # Second pass drops the filter and widens k.
    assert retriever.calls[1][2] is None
    assert retriever.calls[1][1] == 10


async def test_subgraph_stops_after_max_attempts_when_missing() -> None:
    retriever = _AttemptRetriever([[_chunk(0.1)]])
    graph = build_rag_subgraph(retriever, top_k=5, relevance_threshold=0.4, max_attempts=2)
    result = await graph.ainvoke({"query": RagQuery(task_id="t1", objective="q")})

    assert result["assessment"].status == "missing"
    assert len(retriever.calls) == 2


async def test_subgraph_tags_candidates_with_task_id() -> None:
    retriever = _AttemptRetriever([[_chunk(0.9)]])
    graph = build_rag_subgraph(retriever, top_k=5, relevance_threshold=0.4, max_attempts=1)
    result = await graph.ainvoke({"query": RagQuery(task_id="tX", objective="q")})
    assert all(c.task_id == "tX" for c in result["candidates"])


# --- retriever mapping -------------------------------------------------------


def test_build_filter_combinations() -> None:
    assert build_filter(None, None) is None
    assert build_filter("core", None) == {"corpus": "core"}
    assert build_filter(None, "client-server") == {"api_family": "client-server"}
    assert build_filter("core", "client-server") == {
        "$and": [{"corpus": "core"}, {"api_family": "client-server"}]
    }


def test_to_evidence_splits_breadcrumb_and_picks_title() -> None:
    document = Document(
        page_content="A homeserver stores account data.",
        metadata={
            "heading_path": "Client-Server API > Server discovery > Homeserver",
            "source_url": "https://spec.matrix.org/v1.19/client-server-api/#homeserver",
            "corpus": "core",
            "api_family": "client-server",
            "kind": "prose",
            "page": "client-server-api",
        },
    )
    chunk = _to_evidence(document, 0.83)

    assert chunk.heading_path == ["Client-Server API", "Server discovery", "Homeserver"]
    assert chunk.title == "Homeserver"
    assert chunk.score == 0.83
    assert chunk.corpus == "core"


def test_to_evidence_falls_back_to_page_title_without_headings() -> None:
    document = Document(page_content="x", metadata={"page": "rooms", "source_url": "u"})
    chunk = _to_evidence(document, 0.5)
    assert chunk.title == "rooms"
    assert chunk.heading_path == []


class _FakeStore:
    """Duck-typed stand-in for a Chroma collection."""

    def __init__(self, hits: list[tuple[Document, float]]) -> None:
        self._hits = hits
        self.received: tuple[str, int, dict[str, Any] | None] | None = None

    async def asimilarity_search_with_relevance_scores(
        self, query: str, k: int, filter: dict[str, Any] | None = None
    ) -> list[tuple[Document, float]]:
        self.received = (query, k, filter)
        return self._hits[:k]


async def test_chroma_retriever_maps_hits_and_forwards_filter() -> None:
    document = Document(
        page_content="text",
        metadata={"heading_path": "A > B", "source_url": "u", "corpus": "core", "kind": "prose"},
    )
    store = _FakeStore([(document, 0.7)])
    retriever = ChromaRetriever(store)  # type: ignore[arg-type]

    out = await retriever.search("q", 3, where={"corpus": "core"})

    assert out[0].title == "B"
    assert out[0].score == 0.7
    assert store.received == ("q", 3, {"corpus": "core"})


def test_chroma_retriever_from_settings_builds(tmp_path: Path) -> None:
    settings = AgentSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        chroma_persist_dir=str(tmp_path),
        ollama_base_url="http://127.0.0.1:59999",
    )
    retriever = ChromaRetriever.from_settings(settings)
    assert isinstance(retriever, ChromaRetriever)


def test_chroma_retriever_from_settings_forwards_num_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Spy on the embeddings/store constructors so no real client or store is built.
    captured: dict[str, Any] = {}

    def fake_embeddings(**kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(retriever_module, "OllamaEmbeddings", fake_embeddings)
    monkeypatch.setattr(retriever_module, "Chroma", lambda **kwargs: object())

    settings = AgentSettings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        chroma_persist_dir=str(tmp_path),
        embedding_num_thread=10,
    )
    ChromaRetriever.from_settings(settings)

    assert captured["num_thread"] == 10
