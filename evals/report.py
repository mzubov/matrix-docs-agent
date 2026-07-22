"""Render the Markdown evaluation report from the JSON artifacts.

The CLI writes two machine-readable artifacts to ``artifacts/evaluation/``
(``router_results.json`` and ``retrieval_results.json``); this module reads them
back into typed containers and renders ``docs/evaluation.md``. Keeping rendering
separate from running means the report can be regenerated without re-querying any
model, and the table-building is unit-testable on small in-memory artifacts.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from evals.retrieval_eval import RetrievalCaseResult, RetrievalConfigResult, SubgraphCaseResult
from evals.router_eval import RouterModelResult


class DatasetInfo(BaseModel):
    path: str
    total_cases: int
    retrieval_cases: int
    spec_version: str


class IndexInfo(BaseModel):
    embedding_model: str
    collection: str
    persist_dir: str


class RouterArtifact(BaseModel):
    generated_at: str
    dataset: DatasetInfo
    models: list[RouterModelResult] = Field(default_factory=list)


class SubgraphReport(BaseModel):
    top_k: int
    threshold: float
    max_attempts: int
    cases: list[SubgraphCaseResult] = Field(default_factory=list)


class RetrievalArtifact(BaseModel):
    generated_at: str
    dataset: DatasetInfo
    index: IndexInfo
    configs: list[RetrievalConfigResult] = Field(default_factory=list)
    subgraph: SubgraphReport


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _num(value: float) -> str:
    return f"{value:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _best_router(models: list[RouterModelResult]) -> RouterModelResult | None:
    """Highest measured quality: intent accuracy, then exact-match, then faster p50."""
    if not models:
        return None
    return max(
        models,
        key=lambda m: (m.intent_accuracy, m.exact_match_accuracy, -m.warm_p50_s),
    )


def _best_tradeoff(models: list[RouterModelResult]) -> RouterModelResult | None:
    """Best quality/latency trade-off: fastest p50 among the top intent-accuracy tier."""
    if not models:
        return None
    top_intent = max(m.intent_accuracy for m in models)
    tier = [m for m in models if m.intent_accuracy == top_intent]
    return min(tier, key=lambda m: m.warm_p50_s)


def _clarification_summary(models: list[RouterModelResult]) -> tuple[str | None, int, int]:
    """The single clarification case id, and how many models flagged it + asked a question."""
    clarify_id: str | None = None
    passed = 0
    for model in models:
        for case in model.cases:
            if case.expected.needs_clarification:
                clarify_id = case.case_id
                passed += int(case.clarification_ok)
                break
    return clarify_id, passed, len(models)


def _cold(model: RouterModelResult) -> str:
    return f"{model.cold_start_s:.1f}" if model.cold_start_s is not None else "n/a"


def render_router_section(artifact: RouterArtifact) -> str:
    models = sorted(
        artifact.models,
        key=lambda m: (m.intent_accuracy, m.exact_match_accuracy, -m.warm_p50_s),
        reverse=True,
    )
    rows = [
        [
            f"`{m.model}`",
            _pct(m.intent_accuracy),
            _pct(m.exact_match_accuracy),
            _pct(m.valid_output_rate),
            _pct(m.corpus_hint_accuracy),
            _pct(m.api_family_hint_accuracy),
            _pct(m.needs_clarification_accuracy),
            f"{m.warm_p50_s:.2f}",
            f"{m.warm_p95_s:.2f}",
            _cold(m),
        ]
        for m in models
    ]
    table = _table(
        [
            "Model",
            "Intent acc",
            "Exact match",
            "Valid output",
            "Corpus hint",
            "API hint",
            "Clarify flag",
            "Warm p50 (s)",
            "Warm p95 (s)",
            "Cold start (s)",
        ],
        rows,
    )
    best = _best_router(models)
    tradeoff = _best_tradeoff(models)
    clarify_id, clarify_passed, model_count = _clarification_summary(models)
    lines = [
        "## Router node evaluation",
        "",
        f"Classified all **{artifact.dataset.total_cases}** golden cases with each of "
        f"**{len(models)}** generation models. *Intent acc* is the primary metric "
        "(the routing decision that changes the agent's path); *exact match* additionally "
        "requires the clarification flag/question and both soft hints to match. *Valid output* "
        "is the share of cases returning parseable structured output. *Corpus/API hint* accuracy "
        "is exact-equality against the golden hints — the soft, best-effort part of the decision. "
        "Latency is CPU, warm: one discarded warm-up per model (its time reported as *cold "
        "start*), then several timed runs per case reported as p50/p95.",
        "",
        table,
        "",
    ]
    if best is not None and tradeoff is not None:
        lines.append(
            f"**Highest measured quality: `{best.model}`** — {_pct(best.intent_accuracy)} intent "
            f"accuracy, {_pct(best.exact_match_accuracy)} exact match (warm p50 "
            f"{best.warm_p50_s:.2f}s)."
        )
        if tradeoff.model != best.model:
            lines.append(
                f"**Best quality/latency trade-off: `{tradeoff.model}`** — same "
                f"{_pct(tradeoff.intent_accuracy)} intent accuracy at a faster warm p50 "
                f"({tradeoff.warm_p50_s:.2f}s vs {best.warm_p50_s:.2f}s)."
            )
        lines.append("")
    if clarify_id is not None:
        lines += [
            f"Clarification behaviour is exercised by a **single** case (`{clarify_id}`): "
            f"{clarify_passed}/{model_count} models both raised the clarification flag and returned "
            "a non-empty question. This is a smoke test, not a robust clarification evaluation — "
            "the *Clarify flag* column above is the clarification-flag accuracy over all cases "
            "(dominated by the many cases that should **not** clarify).",
            "",
        ]
    if best is not None:
        lines += [
            f"Intent confusion for `{best.model}` (rows = expected, columns = predicted):",
            "",
            _confusion_table(best),
            "",
        ]
    return "\n".join(lines)


def _confusion_table(model: RouterModelResult) -> str:
    labels = sorted(
        {
            *model.intent_confusion.keys(),
            *(p for row in model.intent_confusion.values() for p in row),
        }
    )
    header = ["expected \\ predicted", *labels]
    rows = []
    for expected in labels:
        row = [f"**{expected}**"]
        predicted_counts = model.intent_confusion.get(expected, {})
        row += [str(predicted_counts.get(label, 0)) for label in labels]
        rows.append(row)
    return _table(header, rows)


def _baseline_config(artifact: RetrievalArtifact) -> RetrievalConfigResult | None:
    for config in artifact.configs:
        if config.top_k == 5 and config.threshold == 0.3 and config.use_hints:
            return config
    return None


def _case_diagnostic(case: RetrievalCaseResult) -> str:
    if case.recall < 1.0 and case.facts_overlap == 0.0:
        return "Required section missing and no matched-fact coverage."
    if case.recall < 1.0:
        return (
            f"Only part of the gold evidence retrieved (recall {case.recall:.2f}) — "
            "a required section was not returned."
        )
    if case.facts_overlap == 0.0:
        return (
            "Gold section matched but its required facts are absent from the retrieved "
            "chunk text — section-level match is permissive, or the fact sits in a "
            "neighbouring chunk."
        )
    return "Gold section matched, but only partial required-fact coverage."


def _weak_cases_table(config: RetrievalConfigResult) -> str | None:
    weak = [c for c in config.cases if c.recall < 1.0 or c.facts_overlap < 1.0]
    if not weak:
        return None
    rows = [[c.case_id, _num(c.recall), _num(c.facts_overlap), _case_diagnostic(c)] for c in weak]
    return _table(["Case", "Recall@k", "Facts overlap", "Diagnostic"], rows)


def render_retrieval_section(artifact: RetrievalArtifact) -> str:
    config_rows = [
        [
            c.label,
            str(c.top_k),
            _num(c.threshold),
            "golden" if c.use_hints else "none",
            _pct(c.mean_hit),
            _num(c.mean_recall),
            _num(c.mean_precision),
            _num(c.mean_mrr),
            _num(c.mean_facts_overlap),
        ]
        for c in artifact.configs
    ]
    config_table = _table(
        [
            "Config",
            "k",
            "Threshold",
            "Hints",
            "Hit@k",
            "Recall@k",
            "Precision@k",
            "MRR",
            "Facts overlap",
        ],
        config_rows,
    )

    subgraph_rows = [
        [s.case_id, s.status, str(s.attempts), str(s.relevant_chunk_count)]
        for s in artifact.subgraph.cases
    ]
    subgraph_table = _table(["Case", "Grade", "Attempts", "Relevant chunks"], subgraph_rows)
    strong = sum(1 for s in artifact.subgraph.cases if s.status == "strong")
    total = len(artifact.subgraph.cases)

    lines = [
        "## Retrieval subgraph evaluation",
        "",
        f"Retrieval is bound to the embedding model (`{artifact.index.embedding_model}`) and "
        "the built index, not the generation model, so there is no model sweep here — instead "
        "the `top_k` and relevance `threshold` knobs are swept over the "
        f"**{artifact.dataset.retrieval_cases}** retrieval-evaluated cases. A retrieved chunk "
        "matches a gold entry when its source path and heading section both match. Two caveats "
        "on the metrics: *Precision@k* is **section-match** precision (a chunk on the right "
        "section counts as relevant even if that particular chunk lacks the required fact), and "
        "the hinted configs use the **golden** corpus/API-family hints — an upper bound a real "
        "router only approximates. Treat **Recall@k** and **facts overlap** (a deterministic "
        "keyword-overlap proxy, no LLM judge) as the primary signals.",
        "",
        config_table,
        "",
    ]

    baseline = _baseline_config(artifact)
    if baseline is not None:
        weak_table = _weak_cases_table(baseline)
        if weak_table is not None:
            lines += [
                "**Weak retrieval cases** (baseline k=5, threshold=0.3, golden hints) — where "
                "the golden-set score exposes incomplete evidence the aggregate hides:",
                "",
                weak_table,
                "",
            ]
    baseline_gap = (
        f"recall {_num(baseline.mean_recall)}, facts overlap {_num(baseline.mean_facts_overlap)} "
        "at baseline"
        if baseline is not None
        else "incomplete evidence in several cases"
    )

    lines += [
        "### Runtime retrieval self-assessment",
        "",
        f"The RAG subgraph's own deterministic grader (default settings: k={artifact.subgraph.top_k}, "
        f"threshold={artifact.subgraph.threshold}, max_attempts={artifact.subgraph.max_attempts}) "
        f"marked **{strong}/{total}** cases `strong`. Because the evaluation invokes it without an "
        "`expected_kind`, `strong` here means only *at least one chunk cleared the 0.3 similarity "
        "threshold* — not that the evidence is correct or complete:",
        "",
        subgraph_table,
        "",
        "So the runtime grader classified **every** case as strong, yet the golden-set evaluation "
        f"found incomplete evidence in several ({baseline_gap}). The score-based grader is a good "
        "**empty-retrieval detector**, but it is not a measure of semantic completeness — which is "
        "exactly what the offline golden-set scoring adds.",
        "",
    ]
    return "\n".join(lines)


def _methodology(router: RouterArtifact | None, retrieval: RetrievalArtifact | None) -> str:
    source: RouterArtifact | RetrievalArtifact | None = router or retrieval
    generated = source.generated_at if source is not None else "n/a"
    dataset = source.dataset if source is not None else None
    lines = [
        "# Agent evaluation: router node and retrieval subgraph",
        "",
        f"_Generated: {generated}_",
        "",
        "This report evaluates the two decision-making components of the agentic RAG "
        "workflow against the golden set:",
        "",
        "- the **router node** — the LLM intent classifier that chooses the agent's path;",
        "- the **retrieval subgraph** — the modular RAG retrieval over the Matrix spec index.",
        "",
        "All scoring is deterministic: matched against golden ground truth, with no "
        "LLM-as-judge and no cloud evaluation service (per `CLAUDE.md`).",
    ]
    if dataset is not None:
        lines += [
            "",
            f"Golden set: `{dataset.path}` — {dataset.total_cases} cases "
            f"({dataset.retrieval_cases} retrieval-evaluated), spec `{dataset.spec_version}`.",
        ]
    return "\n".join(lines)


def _find_config(
    artifact: RetrievalArtifact, *, top_k: int, threshold: float, use_hints: bool
) -> RetrievalConfigResult | None:
    for config in artifact.configs:
        if (
            config.top_k == top_k
            and config.threshold == threshold
            and config.use_hints == use_hints
        ):
            return config
    return None


def render_findings(router: RouterArtifact | None, retrieval: RetrievalArtifact | None) -> str:
    """A data-driven summary of the conclusions the numbers support."""
    bullets: list[str] = []

    if router is not None and router.models:
        best = _best_router(list(router.models))
        tradeoff = _best_tradeoff(list(router.models))
        if best is not None:
            bullets.append(
                f"**Router — highest measured quality:** `{best.model}` at "
                f"{_pct(best.intent_accuracy)} intent accuracy "
                f"({_pct(best.exact_match_accuracy)} exact match), warm p50 {best.warm_p50_s:.2f}s."
            )
        if best is not None and tradeoff is not None and tradeoff.model != best.model:
            bullets.append(
                f"**Router — best quality/latency trade-off:** `{tradeoff.model}` matches the top "
                f"{_pct(tradeoff.intent_accuracy)} intent accuracy at a faster warm p50 "
                f"({tradeoff.warm_p50_s:.2f}s vs {best.warm_p50_s:.2f}s) — the trade-off the "
                "speed-only benchmark could not surface."
            )
        unreliable = [m for m in router.models if m.valid_output_rate < 1.0]
        if unreliable:
            names = ", ".join(f"`{m.model}` ({_pct(m.valid_output_rate)})" for m in unreliable)
            bullets.append(
                "**Router — structured-output robustness:** some models did not always "
                f"return parseable structured output: {names}. Intent accuracy is capped by "
                "this, so structured-output reliability is as important as raw classification."
            )
        else:
            bullets.append(
                "**Router — structured-output robustness:** every model returned parseable "
                "structured output on every case."
            )

    if retrieval is not None:
        k3 = _find_config(retrieval, top_k=3, threshold=0.3, use_hints=True)
        k10 = _find_config(retrieval, top_k=10, threshold=0.3, use_hints=True)
        if k3 is not None and k10 is not None and abs(k3.mean_recall - k10.mean_recall) < 1e-9:
            bullets.append(
                f"**Retrieval — k plateaus early:** recall is identical at k=3 and k=10 "
                f"({_num(k3.mean_recall)}), so the gold section is almost always in the top few "
                "hits — raising `top_k` adds noise, not coverage."
            )
        baseline = _find_config(retrieval, top_k=5, threshold=0.3, use_hints=True)
        no_hints = _find_config(retrieval, top_k=5, threshold=0.3, use_hints=False)
        if baseline is not None and no_hints is not None:
            delta = baseline.mean_recall - no_hints.mean_recall
            bullets.append(
                "**Retrieval — correct hints help:** correctly supplied **golden** "
                "corpus/api-family hints lift recall from "
                f"{_num(no_hints.mean_recall)} to {_num(baseline.mean_recall)} (+{_num(delta)}). "
                "This shows correct hints improve retrieval; it is an upper bound, since the best "
                "router only reaches ~50% API-hint accuracy, so the live gain will be smaller."
            )
        threshold_configs = [c for c in retrieval.configs if c.top_k == 5 and c.use_hints]
        if threshold_configs:
            worst = min(threshold_configs, key=lambda c: c.mean_recall)
            bullets.append(
                "**Retrieval — threshold is sensitive:** recall falls to "
                f"{_num(worst.mean_recall)} at threshold {_num(worst.threshold)}; the calibrated "
                "0.3 sits below that cliff, so raising it to be stricter would drop real evidence."
            )

    if not bullets:
        return ""
    return "## Key findings\n\n" + "\n".join(f"- {b}" for b in bullets)


def build_markdown(router: RouterArtifact | None, retrieval: RetrievalArtifact | None) -> str:
    """Assemble the full report from whichever artifacts are available."""
    parts = [_methodology(router, retrieval)]
    findings = render_findings(router, retrieval)
    if findings:
        parts.append(findings)
    if router is not None:
        parts.append(render_router_section(router))
    if retrieval is not None:
        parts.append(render_retrieval_section(retrieval))
    return "\n\n".join(parts).rstrip() + "\n"


def load_router(path: Path) -> RouterArtifact:
    return RouterArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def load_retrieval(path: Path) -> RetrievalArtifact:
    return RetrievalArtifact.model_validate_json(path.read_text(encoding="utf-8"))


def write_report(
    docs_path: Path,
    *,
    router_path: Path | None,
    retrieval_path: Path | None,
) -> Path:
    """Render ``docs_path`` from whichever artifact files exist on disk."""
    router = load_router(router_path) if router_path and router_path.exists() else None
    retrieval = (
        load_retrieval(retrieval_path) if retrieval_path and retrieval_path.exists() else None
    )
    if router is None and retrieval is None:
        raise FileNotFoundError(
            "No evaluation artifacts found — run `python -m evals router` / `retrieval` first."
        )
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    docs_path.write_text(build_markdown(router, retrieval), encoding="utf-8")
    return docs_path


__all__ = [
    "DatasetInfo",
    "IndexInfo",
    "RetrievalArtifact",
    "RouterArtifact",
    "SubgraphReport",
    "build_markdown",
    "load_retrieval",
    "load_router",
    "write_report",
]
