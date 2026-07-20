"""Test the `build` orchestration end-to-end with offline fake embeddings."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from ingestion import pipeline
from ingestion.index import load_index


def _write_manifest(path: Path) -> None:
    path.write_text(
        textwrap.dedent(
            """
            spec:
              repository: matrix-org/matrix-spec
              git_ref: v1.19
              base_url: https://spec.matrix.org/v1.19
            pages:
              - path: /client-server-api/
                corpus: core
                api_family: client-server
            """
        ).strip(),
        encoding="utf-8",
    )


def test_build_indexes_fetched_pages(
    tmp_path: Path, cs_api_html: str, fake_embeddings: Embeddings
) -> None:
    manifest_path = tmp_path / "sources.yaml"
    _write_manifest(manifest_path)

    raw_dir = tmp_path / "raw"
    (raw_dir / "matrix-spec-v1.19").mkdir(parents=True)
    (raw_dir / "matrix-spec-v1.19" / "client-server-api.html").write_text(cs_api_html)

    processed_dir = tmp_path / "processed"
    persist_dir = tmp_path / "index"

    index_path = pipeline.build(
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        persist_dir=persist_dir,
        embeddings=fake_embeddings,
    )

    assert index_path == persist_dir
    # Chunks JSONL written for inspection.
    jsonl = processed_dir / "matrix-spec-v1.19.chunks.jsonl"
    assert jsonl.exists()
    n_chunks = sum(1 for _ in jsonl.open())
    assert n_chunks > 0

    # Every chunk landed in the store and is queryable.
    store = load_index(persist_dir, fake_embeddings)
    assert len(store.get()["ids"]) == n_chunks
    assert store.similarity_search("discovery information", k=1)


def test_build_without_fetched_pages_errors(tmp_path: Path, fake_embeddings: Embeddings) -> None:
    manifest_path = tmp_path / "sources.yaml"
    _write_manifest(manifest_path)

    with pytest.raises(RuntimeError, match="fetch"):
        pipeline.build(
            manifest_path=manifest_path,
            raw_dir=tmp_path / "empty-raw",
            processed_dir=tmp_path / "processed",
            persist_dir=tmp_path / "index",
            embeddings=fake_embeddings,
        )
