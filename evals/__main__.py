"""Command-line interface for the evaluation harness.

uv run python -m evals retrieval   # score the retrieval subgraph -> artifacts
uv run python -m evals router      # sweep the router over models  -> artifacts
uv run python -m evals report      # render docs/evaluation.md from artifacts
uv run python -m evals all         # retrieval + router + report

The heavy commands (`router`, `retrieval`) need a live Ollama endpoint and the built
index (`data/index`); `report` is offline and only reads the JSON artifacts.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import typer

from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.infrastructure.llm import build_chat_model
from matrix_docs_agent.rag.retriever import ChromaRetriever

from evals import report
from evals.dataset import DEFAULT_DATASET_PATH, all_cases, load_dataset, retrieval_cases
from evals.report import (
    DatasetInfo,
    IndexInfo,
    RetrievalArtifact,
    RouterArtifact,
    SubgraphReport,
)
from evals.retrieval_eval import DEFAULT_CONFIGS, evaluate_subgraph, sweep_retrieval
from evals.router_eval import sweep_router

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("evals")

#: The router model sweep: the CPU benchmark models (docs/model-benchmark.md) plus a
#: few extra small instruct models worth trying for structured classification.
BENCHMARK_MODELS = [
    "granite3.1-moe:1b",
    "llama3.2:1b",
    "qwen2.5:1.5b-instruct",
    "qwen3:1.7b",
    "llama3.2:3b",
    "qwen2.5:3b-instruct",
    "qwen3:4b-instruct",
]
EXTRA_MODELS = ["gemma3:1b", "gemma3:4b", "granite3.3:2b"]
DEFAULT_ROUTER_MODELS = [*BENCHMARK_MODELS, *EXTRA_MODELS]

DEFAULT_OUTPUT_DIR = Path("artifacts/evaluation")
DEFAULT_DOCS_PATH = Path("docs/evaluation.md")
ROUTER_ARTIFACT = "router_results.json"
RETRIEVAL_ARTIFACT = "retrieval_results.json"

app = typer.Typer(
    help="Evaluate the router node and the retrieval subgraph against the golden set.",
    no_args_is_help=True,
    add_completion=False,
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dataset_info(dataset_path: Path) -> DatasetInfo:
    dataset = load_dataset(dataset_path)
    return DatasetInfo(
        path=str(dataset_path),
        total_cases=len(dataset.cases),
        retrieval_cases=sum(1 for c in dataset.cases if c.evaluate_retrieval),
        spec_version=dataset.spec_version,
    )


def _write_json(path: Path, model: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = model.model_dump_json(indent=2)  # type: ignore[attr-defined]
    path.write_text(payload, encoding="utf-8")


@app.command()
def router(
    dataset: Path = typer.Option(DEFAULT_DATASET_PATH, help="Golden set YAML."),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, help="Where to write artifacts."),
    models: list[str] = typer.Option(
        DEFAULT_ROUTER_MODELS, "--model", help="Generation models to sweep (repeatable)."
    ),
    repeats: int = typer.Option(3, help="Warm timed runs per case (latency stability)."),
    warmup: bool = typer.Option(True, help="Time one discarded warm-up call as cold-start."),
    ollama_url: str | None = typer.Option(None, help="Override OLLAMA_BASE_URL."),
) -> None:
    """Sweep the router node across models and write ``router_results.json``."""
    cases = all_cases(dataset)

    def _factory(name: str):
        settings = AgentSettings(generation_model=name)
        if ollama_url:
            settings = settings.model_copy(update={"ollama_base_url": ollama_url})
        return build_chat_model(settings)

    log.info(
        "router_eval_start models=%d cases=%d repeats=%d warmup=%s",
        len(models),
        len(cases),
        repeats,
        warmup,
    )
    results = asyncio.run(
        sweep_router(
            models,
            cases,
            model_factory=_factory,
            on_model=lambda name: log.info("router_eval_model model=%s", name),
            repeats=repeats,
            warmup=warmup,
        )
    )
    artifact = RouterArtifact(generated_at=_now(), dataset=_dataset_info(dataset), models=results)
    path = output_dir / ROUTER_ARTIFACT
    _write_json(path, artifact)
    for m in sorted(results, key=lambda r: (r.intent_accuracy, -r.warm_p50_s), reverse=True):
        cold = f"{m.cold_start_s:5.1f}s" if m.cold_start_s is not None else "   n/a"
        typer.echo(
            f"{m.model:24s} intent={m.intent_accuracy:6.1%} "
            f"exact={m.exact_match_accuracy:6.1%} valid={m.valid_output_rate:6.1%} "
            f"p50={m.warm_p50_s:5.2f}s p95={m.warm_p95_s:5.2f}s cold={cold}"
        )
    typer.echo(f"Wrote {path}")


@app.command()
def retrieval(
    dataset: Path = typer.Option(DEFAULT_DATASET_PATH, help="Golden set YAML."),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, help="Where to write artifacts."),
    ollama_url: str | None = typer.Option(None, help="Override OLLAMA_BASE_URL."),
) -> None:
    """Score the retrieval subgraph (config sweep) and write ``retrieval_results.json``."""
    cases = retrieval_cases(dataset)
    settings = AgentSettings()
    if ollama_url:
        settings = settings.model_copy(update={"ollama_base_url": ollama_url})
    retriever = ChromaRetriever.from_settings(settings)

    log.info("retrieval_eval_start cases=%d configs=%d", len(cases), len(DEFAULT_CONFIGS))
    configs = asyncio.run(sweep_retrieval(retriever, cases))
    subgraph_cases = asyncio.run(
        evaluate_subgraph(
            retriever,
            cases,
            top_k=settings.retrieval_top_k,
            relevance_threshold=settings.retrieval_relevance_threshold,
            max_attempts=settings.rag_max_attempts,
        )
    )
    artifact = RetrievalArtifact(
        generated_at=_now(),
        dataset=_dataset_info(dataset),
        index=IndexInfo(
            embedding_model=settings.embedding_model,
            collection=settings.chroma_collection,
            persist_dir=settings.chroma_persist_dir,
        ),
        configs=configs,
        subgraph=SubgraphReport(
            top_k=settings.retrieval_top_k,
            threshold=settings.retrieval_relevance_threshold,
            max_attempts=settings.rag_max_attempts,
            cases=subgraph_cases,
        ),
    )
    path = output_dir / RETRIEVAL_ARTIFACT
    _write_json(path, artifact)
    for c in configs:
        typer.echo(
            f"{c.label:22s} hit={c.mean_hit:6.1%} recall={c.mean_recall:.3f} "
            f"mrr={c.mean_mrr:.3f} facts={c.mean_facts_overlap:.3f}"
        )
    typer.echo(f"Wrote {path}")


@app.command(name="report")
def report_cmd(
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, help="Artifacts directory."),
    docs_path: Path = typer.Option(DEFAULT_DOCS_PATH, help="Markdown report to write."),
) -> None:
    """Render the Markdown report from the JSON artifacts (offline)."""
    path = report.write_report(
        docs_path,
        router_path=output_dir / ROUTER_ARTIFACT,
        retrieval_path=output_dir / RETRIEVAL_ARTIFACT,
    )
    typer.echo(f"Wrote {path}")


@app.command()
def all(  # noqa: A001 - Typer command name, matches the CLI verb
    dataset: Path = typer.Option(DEFAULT_DATASET_PATH, help="Golden set YAML."),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, help="Where to write artifacts."),
    docs_path: Path = typer.Option(DEFAULT_DOCS_PATH, help="Markdown report to write."),
    ollama_url: str | None = typer.Option(None, help="Override OLLAMA_BASE_URL."),
) -> None:
    """Run retrieval, then router, then render the report."""
    retrieval(dataset=dataset, output_dir=output_dir, ollama_url=ollama_url)
    router(
        dataset=dataset, output_dir=output_dir, models=DEFAULT_ROUTER_MODELS, ollama_url=ollama_url
    )
    report_cmd(output_dir=output_dir, docs_path=docs_path)


if __name__ == "__main__":
    app()
