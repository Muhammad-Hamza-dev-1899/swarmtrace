"""SwarmTrace command-line interface (Typer + rich)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from swarmtrace import __version__
from swarmtrace.config import Config, load_config
from swarmtrace.evaluate import evaluate as run_evaluation
from swarmtrace.generate import generate_to_dir
from swarmtrace.io import read_dataset, read_json
from swarmtrace.pipeline import DetectionResult, detect, save_detection
from swarmtrace.report import render_report
from swarmtrace.schema import Dataset

app = typer.Typer(
    name="swarmtrace",
    help="Explainable detection of Coordinated Inauthentic Behaviour (CIB).",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="YAML config merged over the defaults.")
]
DataOpt = Annotated[Path, typer.Option("--data", "-d", help="Directory with the CSV files.")]
OutOpt = Annotated[Path, typer.Option("--out", "-o", help="Output directory.")]

STEP_LABELS = {
    "temporal": "Temporal co-action signal",
    "content": "Near-duplicate content signal (MinHash LSH)",
    "entities": "Shared rare-entity signal",
    "profile": "Profile suspicion scores",
    "fusion": "Fusing edges",
    "louvain": "Louvain community detection",
    "scoring": "Scoring clusters and building evidence cards",
}


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"swarmtrace {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """SwarmTrace: find coordinated account clusters and explain why they were flagged."""


@contextmanager
def _progress() -> Iterator[Callable[[str], None]]:
    """Yield a callback that advances a rich progress display, one line per step."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        state: dict[str, Any] = {"task": None}

        def step(name: str) -> None:
            if state["task"] is not None:
                progress.update(state["task"], completed=1)
            state["task"] = progress.add_task(STEP_LABELS.get(name, name), total=1)

        yield step
        if state["task"] is not None:
            progress.update(state["task"], completed=1)


def _load_cfg(config: Path | None, seed: int | None = None) -> Config:
    cfg = load_config(config)
    if seed is not None:
        cfg.generator.seed = seed
    return cfg


def _detect(ds: Dataset, cfg: Config) -> DetectionResult:
    with _progress() as step:
        return detect(ds, cfg, progress=step)


def _metrics_table(metrics: dict[str, Any]) -> Table:
    table = Table(title="SwarmTrace evaluation", header_style="bold cyan", show_lines=False)
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Precision", f"{metrics['precision']:.3f}")
    table.add_row("Recall", f"{metrics['recall']:.3f}")
    table.add_row("F1", f"[bold]{metrics['f1']:.3f}[/bold]")
    for camp, r in metrics["per_campaign_recall"].items():
        table.add_row(f"Recall · {camp}", f"{r['recall']:.3f} ({r['detected']}/{r['accounts']})")
    hn = metrics["hard_negatives"]
    table.add_row(
        "Hard-negative FP",
        f"{hn['false_positives']}/{hn['accounts']} ({100 * hn['fp_rate']:.1f}%)",
    )
    table.add_row("Flagged clusters", str(metrics["flagged_clusters"]))
    table.add_row("Flagged accounts", str(metrics["flagged_accounts"]))
    return table


def _detection_table(result: DetectionResult) -> Table:
    table = Table(title="Flagged clusters", header_style="bold magenta")
    for col, just in [
        ("Cluster", "right"),
        ("Size", "right"),
        ("Score", "right"),
        ("Pattern", "left"),
    ]:
        table.add_column(col, justify=just)  # type: ignore[arg-type]
    for card in result.cards:
        table.add_row(str(card.cluster_id), str(card.size), f"{card.score:.2f}", card.pattern)
    return table


@app.command()
def generate(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    out: OutOpt = Path("data/demo"),
    config: ConfigOpt = None,
    n_organic: Annotated[int | None, typer.Option(help="Organic accounts.")] = None,
    n_amplifier: Annotated[int | None, typer.Option(help="Amplifier accounts.")] = None,
    n_copypasta: Annotated[int | None, typer.Option(help="Copypasta accounts.")] = None,
    n_hijack: Annotated[int | None, typer.Option(help="Hashtag-hijack accounts.")] = None,
    n_spike: Annotated[int | None, typer.Option(help="Breaking-news spike accounts.")] = None,
    days: Annotated[int | None, typer.Option(help="Observation window in days.")] = None,
) -> None:
    """Generate a synthetic world with planted campaigns."""
    cfg = _load_cfg(config, seed)
    overrides = {
        "n_organic": n_organic,
        "n_amplifier": n_amplifier,
        "n_copypasta": n_copypasta,
        "n_hijack": n_hijack,
        "n_spike": n_spike,
        "days": days,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg.generator, key, value)
    t0 = time.perf_counter()
    with console.status("Generating synthetic world..."):
        ds = generate_to_dir(cfg.generator, out)
    assert ds.ground_truth is not None
    counts = ds.ground_truth["campaign"].value_counts().to_dict()
    console.print(
        f"[green]✓[/green] {ds.n_accounts:,} accounts, {ds.n_posts:,} posts → [bold]{out}[/bold] "
        f"in {time.perf_counter() - t0:.1f}s  {counts}"
    )


@app.command()
def analyze(
    data: DataOpt = Path("data/demo"), out: OutOpt = Path("out"), config: ConfigOpt = None
) -> None:
    """Run detection and write edges, clusters and evidence cards."""
    cfg = _load_cfg(config)
    ds = read_dataset(data, with_ground_truth=False)
    result = _detect(ds, cfg)
    paths = save_detection(result, out)
    console.print(_detection_table(result))
    console.print(f"[green]✓[/green] wrote {', '.join(str(p) for p in paths.values())}")


@app.command()
def evaluate(
    data: DataOpt = Path("data/demo"),
    out: OutOpt = Path("out"),
    config: ConfigOpt = None,
    ablation: Annotated[bool, typer.Option(help="Also run the ablation study.")] = True,
) -> None:
    """Evaluate detection against ground truth (P/R/F1, per-campaign recall, ablation)."""
    cfg = _load_cfg(config)
    ds = read_dataset(data)
    result = _detect(ds, cfg)
    with console.status("Evaluating and running ablation..."):
        metrics = run_evaluation(ds, cfg, out_dir=out, result=result, with_ablation=ablation)
    console.print(_metrics_table(metrics))
    console.print(
        f"[green]✓[/green] wrote {out / 'metrics.json'}"
        + (f" and {out / 'ablation.md'}" if ablation else "")
    )


@app.command()
def report(
    data: DataOpt = Path("data/demo"), out: OutOpt = Path("out"), config: ConfigOpt = None
) -> None:
    """Write a self-contained HTML report (uses out/metrics.json when present)."""
    cfg = _load_cfg(config)
    ds = read_dataset(data, with_ground_truth=False)
    result = _detect(ds, cfg)
    metrics_path = out / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else None
    path = render_report(
        ds, result, out / "report.html", metrics=metrics, data_dir=data, tau=cfg.scoring.tau
    )
    console.print(f"[green]✓[/green] wrote {path}")


@app.command("run-all")
def run_all(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    data: DataOpt = Path("data/demo"),
    out: OutOpt = Path("out"),
    config: ConfigOpt = None,
) -> None:
    """Generate → analyze → evaluate → report, end to end."""
    t0 = time.perf_counter()
    cfg = _load_cfg(config, seed)
    console.print(
        Panel.fit(f"SwarmTrace {__version__} · seed {seed} · data {data} · out {out}", style="cyan")
    )
    with console.status("Generating synthetic world..."):
        generate_to_dir(cfg.generator, data)
    ds = read_dataset(data)
    console.print(f"[green]✓[/green] generated {ds.n_accounts:,} accounts, {ds.n_posts:,} posts")
    result = _detect(ds, cfg)
    save_detection(result, out)
    with console.status("Evaluating and running ablation..."):
        metrics = run_evaluation(ds, cfg, out_dir=out, result=result)
    with console.status("Rendering HTML report..."):
        render_report(
            ds.without_ground_truth(),
            result,
            out / "report.html",
            metrics=metrics,
            data_dir=data,
            tau=cfg.scoring.tau,
        )
    console.print(_detection_table(result))
    console.print(_metrics_table(metrics))
    elapsed = time.perf_counter() - t0
    console.print(
        f"[green]✓[/green] done in [bold]{elapsed:.1f}s[/bold] → {out}/metrics.json, "
        f"ablation.md, evidence_cards.json, clusters.json, edges.parquet, report.html"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
