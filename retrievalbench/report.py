"""Render benchmark results as a rich table, Markdown, or JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

from retrievalbench.evaluation import BenchmarkResult


def _columns(result: BenchmarkResult) -> list[str]:
    cols = ["retriever", *result.metrics]
    if result.dimensions:
        cols += [f"judge:{d}" for d in result.dimensions]
        cols.append("judge:overall")
    cols += ["index_s", "q_ms"]
    return cols


def _row_values(result: BenchmarkResult, r) -> list[str]:
    row = [r.name]
    row += [f"{r.metrics.get(m, 0.0):.4f}" for m in result.metrics]
    if result.dimensions:
        row += [f"{r.judge_scores.get(d, 0.0):.3f}" for d in result.dimensions]
        row.append(f"{(r.judge_overall or 0.0):.3f}")
    row += [f"{r.index_seconds:.3f}", f"{r.avg_query_ms:.2f}"]
    return row


def render_table(result: BenchmarkResult, console: Console | None = None) -> None:
    """Pretty-print results to the terminal, highlighting the best per column."""
    console = console or Console()
    columns = _columns(result)
    table = Table(title="RetrievalBench results", show_lines=False)
    for col in columns:
        table.add_column(col, justify="left" if col == "retriever" else "right")

    # Figure out the winning retriever for each numeric "higher is better" column.
    score_cols = list(result.metrics) + (
        [f"judge:{d}" for d in result.dimensions] + ["judge:overall"]
        if result.dimensions
        else []
    )
    best: dict[str, str] = {}
    for col in score_cols:
        best[col] = max(
            result.retrievers, key=lambda r, c=col: _numeric(result, r, c), default=None
        ).name if result.retrievers else None

    for r in result.retrievers:
        cells = _row_values(result, r)
        styled = []
        for col, cell in zip(columns, cells):
            if col in best and best[col] == r.name and len(result.retrievers) > 1:
                styled.append(f"[bold green]{cell}[/bold green]")
            else:
                styled.append(cell)
        table.add_row(*styled)

    console.print(table)
    meta = (
        f"{result.num_queries} queries over {result.num_documents} documents"
        + (f" | judge: {result.judge_provider}" if result.judge_provider else "")
    )
    console.print(f"[dim]{meta}[/dim]")


def _numeric(result: BenchmarkResult, r, col: str) -> float:
    if col == "judge:overall":
        return r.judge_overall or 0.0
    if col.startswith("judge:"):
        return r.judge_scores.get(col[len("judge:") :], 0.0)
    return r.metrics.get(col, 0.0)


def to_markdown(result: BenchmarkResult) -> str:
    columns = _columns(result)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for r in result.retrievers:
        lines.append("| " + " | ".join(_row_values(result, r)) + " |")
    lines.append("")
    lines.append(
        f"_{result.num_queries} queries over {result.num_documents} documents"
        + (f"; judge: {result.judge_provider}_" if result.judge_provider else "_")
    )
    return "\n".join(lines)


def to_dict(result: BenchmarkResult) -> dict:
    return {
        "num_documents": result.num_documents,
        "num_queries": result.num_queries,
        "metrics": result.metrics,
        "dimensions": result.dimensions,
        "judge_provider": result.judge_provider,
        "retrievers": [asdict(r) for r in result.retrievers],
    }


def write_outputs(result: BenchmarkResult, formats: list[str], path: str | None) -> list[str]:
    """Write requested non-table outputs to ``path`` (a directory). Returns paths."""
    written: list[str] = []
    if not path:
        return written
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "json" in formats:
        p = out_dir / "results.json"
        p.write_text(json.dumps(to_dict(result), indent=2))
        written.append(str(p))
    if "markdown" in formats:
        p = out_dir / "results.md"
        p.write_text(to_markdown(result))
        written.append(str(p))
    return written
