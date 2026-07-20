"""Command-line interface for the ingestion pipeline.

uv run python -m ingestion fetch    # download rendered spec pages
uv run python -m ingestion build    # extract -> chunk -> index
"""

import asyncio
import logging
from pathlib import Path

import typer

from ingestion import pipeline
from ingestion.sources import DEFAULT_MANIFEST_PATH

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

app = typer.Typer(
    help="Build the Matrix specification RAG corpus.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def fetch(
    manifest: Path = typer.Option(DEFAULT_MANIFEST_PATH, help="Path to sources.yaml."),
) -> None:
    """Download the rendered specification pages named in the manifest."""
    paths = asyncio.run(pipeline.fetch(manifest_path=manifest))
    typer.echo(f"Fetched {len(paths)} pages.")


@app.command()
def build(
    manifest: Path = typer.Option(DEFAULT_MANIFEST_PATH, help="Path to sources.yaml."),
) -> None:
    """Extract, chunk and index the fetched pages into the Chroma store."""
    index_path = pipeline.build(manifest_path=manifest)
    typer.echo(f"Index ready at {index_path}")


if __name__ == "__main__":
    app()
