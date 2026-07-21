"""Tests for Markdown report rendering from in-memory artifacts."""

from __future__ import annotations

from pathlib import Path

from evals.report import (
    DatasetInfo,
    IndexInfo,
    RetrievalArtifact,
    RouterArtifact,
    SubgraphReport,
    build_markdown,
    load_retrieval,
    load_router,
    render_findings,
    write_report,
)
from evals.retrieval_eval import RetrievalCaseResult, RetrievalConfigResult, SubgraphCaseResult
from evals.router_eval import RouterModelResult

_DATASET = DatasetInfo(
    path="evals/questions.yaml", total_cases=20, retrieval_cases=11, spec_version="v1.19"
)

_ROUTER = RouterArtifact(
    generated_at="2026-07-21T00:00:00+00:00",
    dataset=_DATASET,
    models=[
        RouterModelResult(
            model="granite3.1-moe:1b",
            intent_accuracy=0.9,
            exact_match_accuracy=0.7,
            valid_output_rate=1.0,
            mean_latency_s=1.5,
            intent_confusion={"matrix_question": {"matrix_question": 10, "out_of_scope": 1}},
        ),
        RouterModelResult(
            model="llama3.2:1b",
            intent_accuracy=0.6,
            exact_match_accuracy=0.3,
            valid_output_rate=0.8,
            mean_latency_s=2.0,
        ),
    ],
)

_RETRIEVAL = RetrievalArtifact(
    generated_at="2026-07-21T00:00:00+00:00",
    dataset=_DATASET,
    index=IndexInfo(
        embedding_model="embeddinggemma", collection="matrix-spec", persist_dir="data/index"
    ),
    configs=[
        RetrievalConfigResult(
            label="k=5 (baseline)",
            top_k=5,
            threshold=0.3,
            use_hints=True,
            mean_hit=0.91,
            mean_recall=0.85,
            mean_precision=0.5,
            mean_mrr=0.8,
            mean_facts_overlap=0.7,
            cases=[
                RetrievalCaseResult(
                    case_id="matrix-001",
                    question="q",
                    hit=1.0,
                    recall=1.0,
                    precision=0.5,
                    mrr=1.0,
                    facts_overlap=1.0,
                )
            ],
        )
    ],
    subgraph=SubgraphReport(
        top_k=5,
        threshold=0.3,
        max_attempts=2,
        cases=[
            SubgraphCaseResult(
                case_id="matrix-001", status="strong", attempts=1, relevant_chunk_count=3
            )
        ],
    ),
)


def test_build_markdown_includes_both_sections_and_best_model() -> None:
    md = build_markdown(_ROUTER, _RETRIEVAL)
    assert "# Agent evaluation" in md
    assert "## Router node evaluation" in md
    assert "## Retrieval subgraph evaluation" in md
    # Best model is the higher-intent-accuracy one, and its row comes first.
    assert "Best model: `granite3.1-moe:1b`" in md
    assert md.index("granite3.1-moe:1b") < md.index("llama3.2:1b")
    # Percentages and index metadata are rendered.
    assert "90.0%" in md
    assert "embeddinggemma" in md


def test_build_markdown_tolerates_missing_artifact() -> None:
    only_router = build_markdown(_ROUTER, None)
    assert "## Router node evaluation" in only_router
    assert "## Retrieval subgraph evaluation" not in only_router


def _config(label: str, k: int, thr: float, hints: bool, recall: float) -> RetrievalConfigResult:
    return RetrievalConfigResult(
        label=label, top_k=k, threshold=thr, use_hints=hints, mean_recall=recall, mean_hit=recall
    )


def test_render_findings_summarises_router_and_retrieval() -> None:
    retrieval = _RETRIEVAL.model_copy(
        update={
            "configs": [
                _config("k=3", 3, 0.3, True, 0.92),
                _config("k=5", 5, 0.3, True, 0.92),
                _config("k=10", 10, 0.3, True, 0.92),
                _config("thr=0.5", 5, 0.5, True, 0.32),
                _config("no-hints", 5, 0.3, False, 0.83),
            ]
        }
    )
    findings = render_findings(_ROUTER, retrieval)
    assert "## Key findings" in findings
    assert "best model:" in findings
    assert "k plateaus early" in findings  # k=3 == k=10 recall
    assert "soft hints help" in findings  # baseline 0.92 > no-hints 0.83
    assert "threshold is sensitive" in findings  # worst recall 0.32


def test_render_findings_flags_invalid_structured_output() -> None:
    # llama3.2:1b in the fixture has valid_output_rate 0.8.
    findings = render_findings(_ROUTER, None)
    assert "structured-output robustness" in findings
    assert "llama3.2:1b" in findings


def test_write_report_roundtrips_through_disk(tmp_path: Path) -> None:
    router_path = tmp_path / "router_results.json"
    retrieval_path = tmp_path / "retrieval_results.json"
    router_path.write_text(_ROUTER.model_dump_json(), encoding="utf-8")
    retrieval_path.write_text(_RETRIEVAL.model_dump_json(), encoding="utf-8")

    assert load_router(router_path).models[0].model == "granite3.1-moe:1b"
    assert load_retrieval(retrieval_path).index.embedding_model == "embeddinggemma"

    docs = tmp_path / "docs" / "evaluation.md"
    write_report(docs, router_path=router_path, retrieval_path=retrieval_path)
    assert docs.exists()
    assert "## Router node evaluation" in docs.read_text(encoding="utf-8")
