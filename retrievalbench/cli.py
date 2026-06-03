"""Command-line interface for RetrievalBench."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from retrievalbench import __version__
from retrievalbench.config import (
    BenchmarkConfig,
    DimensionConfig,
    JudgeConfig,
    RetrieverConfig,
    load_config,
)
from retrievalbench.evaluation import run_benchmark
from retrievalbench.report import render_table, write_outputs

app = typer.Typer(
    add_completion=False,
    help="Benchmark retrieval strategies with LLM-based quality scoring.",
)
console = Console()


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", exists=True, help="YAML config file."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Directory for json/md output."),
):
    """Run a benchmark from a YAML config."""
    cfg = load_config(config)
    if output is not None:
        cfg.output.path = str(output)

    result = run_benchmark(cfg, progress=lambda m: console.print(f"[dim]{m}[/dim]"))
    console.print()
    render_table(result, console)

    written = write_outputs(result, cfg.output.formats, cfg.output.path)
    for p in written:
        console.print(f"[green]wrote[/green] {p}")


@app.command()
def demo():
    """Run a zero-setup benchmark on the built-in demo dataset (BM25 + mock judge)."""
    cfg = BenchmarkConfig(
        use_demo_data=True,
        top_k=5,
        metrics=["ndcg@5", "recall@5", "mrr", "hit_rate@5"],
        retrievers=[
            RetrieverConfig(type="bm25", name="bm25", params={"k1": 1.5, "b": 0.75}),
        ],
        judge=JudgeConfig(
            enabled=True,
            provider="mock",
            judge_top_k=3,
            dimensions=[
                DimensionConfig(name="relevance", description="Does the document answer the query?"),
                DimensionConfig(name="specificity", description="Is the document precise and on-topic?"),
            ],
        ),
    )
    result = run_benchmark(cfg)
    render_table(result, console)
    console.print(
        "\n[dim]This is the offline demo. Edit a config and run "
        "'retrievalbench run -c config.yaml' for real models.[/dim]"
    )


@app.command()
def init(
    output: Path = typer.Option("retrievalbench.yaml", "--output", "-o", help="Where to write the config."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
):
    """Write an example config file you can edit."""
    template = Path(__file__).parent / "templates" / "example.yaml"
    if output.exists() and not force:
        console.print(f"[red]{output} already exists. Use --force to overwrite.[/red]")
        raise typer.Exit(code=1)
    output.write_text(template.read_text())
    console.print(f"[green]wrote[/green] {output}")


@app.command()
def version():
    """Print the installed version."""
    console.print(f"retrievalbench {__version__}")


if __name__ == "__main__":  # pragma: no cover
    app()
