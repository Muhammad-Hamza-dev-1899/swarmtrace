"""SwarmTrace command-line interface (Typer + rich)."""

from __future__ import annotations

import json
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
from swarmtrace.benchmark import HELD_OUT_SEEDS, run_benchmark, summarize, write_benchmark
from swarmtrace.config import Config, load_config
from swarmtrace.evaluate import edge_threshold_sweep, stable_tau_range, sweep_markdown, tau_sweep
from swarmtrace.evaluate import evaluate as run_evaluation
from swarmtrace.explain import explain_account
from swarmtrace.export import GRAPH_FORMATS, export_graph, write_briefing
from swarmtrace.generate import generate_to_dir
from swarmtrace.io import read_dataset, read_json, write_json
from swarmtrace.pipeline import DetectionResult, detect, save_detection
from swarmtrace.report import render_report
from swarmtrace.schema import Dataset, check_dataset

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
    sweep: Annotated[bool, typer.Option(help="Also run the threshold sweeps.")] = True,
) -> None:
    """Evaluate detection against ground truth (P/R/F1, per-campaign recall, ablation)."""
    cfg = _load_cfg(config)
    ds = read_dataset(data)
    result = _detect(ds, cfg)
    with console.status("Evaluating, running ablation and sweeps..."):
        metrics = run_evaluation(
            ds, cfg, out_dir=out, result=result, with_ablation=ablation, with_sweep=sweep
        )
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
        write_briefing(result, ds, cfg, out / "evidence_cards.md", metrics, data_dir=data)
        export_graph(result, ds, out / "graph.gexf", "gexf")
    console.print(_detection_table(result))
    console.print(_metrics_table(metrics))
    elapsed = time.perf_counter() - t0
    console.print(
        f"[green]✓[/green] done in [bold]{elapsed:.1f}s[/bold] → {out}/metrics.json, "
        "ablation.md, sweep.md, evidence_cards.json, evidence_cards.md, clusters.json, "
        "edges.parquet, graph.gexf, report.html"
    )


@app.command()
def explain(
    account: Annotated[str, typer.Argument(help="Account id to explain, e.g. a00840.")],
    data: DataOpt = Path("data/demo"),
    config: ConfigOpt = None,
    top: Annotated[int, typer.Option(help="Number of strongest links to show.")] = 8,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of tables.")] = False,
) -> None:
    """Explain why one account is (or is not) part of a flagged cluster."""
    cfg = _load_cfg(config)
    ds = read_dataset(data, with_ground_truth=False)
    result = detect(ds, cfg) if as_json else _detect(ds, cfg)
    try:
        e = explain_account(account, ds, result, cfg, top_k=top)
    except KeyError as exc:
        console.print(f"[red]✗[/red] {exc.args[0]}")
        raise typer.Exit(code=1) from exc
    if as_json:
        typer.echo(json.dumps(e.to_dict(), indent=2, ensure_ascii=False))
        return
    style = "red" if e.cluster_flagged else "green"
    status = "FLAGGED" if e.cluster_flagged else "not flagged"
    console.print(
        Panel(e.summary, title=f"{e.account_id} · @{e.username} · {status}", border_style=style)
    )
    prof = Table(title="Profile components", header_style="bold cyan")
    prof.add_column("Component")
    prof.add_column("Value", justify="right")
    for k, v in e.profile_components.items():
        prof.add_row(k.replace("_", " "), f"{v:.2f}")
    prof.add_row("[bold]profile score[/bold]", f"[bold]{e.profile_score:.2f}[/bold]")
    console.print(prof)
    links = Table(title=f"Strongest links ({e.n_links} total)", header_style="bold magenta")
    for col in (
        "Partner",
        "Username",
        "Cluster",
        "Fused",
        "Temporal",
        "Content",
        "Entities",
        "In graph",
    ):
        links.add_column(col, justify="left" if col in ("Partner", "Username") else "right")
    for link in e.links:
        links.add_row(
            link.partner,
            f"@{link.partner_username}",
            "-" if link.partner_cluster is None else str(link.partner_cluster),
            f"{link.fused:.2f}",
            f"{link.temporal:.2f}",
            f"{link.content:.2f}",
            f"{link.entities:.2f}",
            "✓" if link.in_graph else "·",
        )
    console.print(links)


@app.command()
def export(
    data: DataOpt = Path("data/demo"),
    out: OutOpt = Path("out"),
    config: ConfigOpt = None,
    fmt: Annotated[str, typer.Option("--format", "-f", help="md, gexf, graphml or all.")] = "all",
) -> None:
    """Export an analyst briefing (Markdown) and/or the graph for Gephi / Cytoscape."""
    choices = ("md", *GRAPH_FORMATS, "all")
    if fmt not in choices:
        console.print(f"[red]✗[/red] --format must be one of {', '.join(choices)}")
        raise typer.Exit(code=2)
    cfg = _load_cfg(config)
    ds = read_dataset(data, with_ground_truth=False)
    result = _detect(ds, cfg)
    metrics_path = out / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else None
    written: list[Path] = []
    if fmt in ("md", "all"):
        written.append(write_briefing(result, ds, cfg, out / "evidence_cards.md", metrics, data))
    for g in GRAPH_FORMATS:
        if fmt in (g, "all"):
            written.append(export_graph(result, ds, out / f"graph.{g}", g))
    console.print(f"[green]✓[/green] wrote {', '.join(str(p) for p in written)}")


@app.command()
def sweep(
    data: DataOpt = Path("data/demo"),
    out: OutOpt = Path("out"),
    config: ConfigOpt = None,
) -> None:
    """Threshold sensitivity: P/R/F1 as τ and the edge threshold vary."""
    cfg = _load_cfg(config)
    ds = read_dataset(data)
    if ds.ground_truth is None:
        console.print("[red]✗[/red] sweep needs ground_truth.csv")
        raise typer.Exit(code=1)
    result = _detect(ds, cfg)
    with console.status("Sweeping thresholds..."):
        taus = tau_sweep(result, cfg, ds.ground_truth)
        edges = edge_threshold_sweep(ds, cfg, result.signals, ds.ground_truth)
    lo, hi = stable_tau_range(taus)
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        {"tau": taus, "edge_threshold": edges, "stable_tau_range": [lo, hi]}, out / "sweep.json"
    )
    (out / "sweep.md").write_text(sweep_markdown(taus, edges), encoding="utf-8")
    table = Table(title="τ sweep (every 0.1)", header_style="bold cyan")
    for col in ("τ", "Precision", "Recall", "F1", "Hard-neg FP"):
        table.add_column(col, justify="right")
    for r in taus:
        if abs(r["value"] * 10 - round(r["value"] * 10)) < 1e-9:
            marker = " ◀" if abs(r["value"] - cfg.scoring.tau) < 0.051 else ""
            table.add_row(
                f"{r['value']:.2f}{marker}",
                f"{r['precision']:.3f}",
                f"{r['recall']:.3f}",
                f"{r['f1']:.3f}",
                str(r["hard_negative_fp"]),
            )
    console.print(table)
    console.print(
        f"F1 stays within 0.01 of its best for τ in [bold]{lo:.2f} – {hi:.2f}[/bold] "
        f"(configured τ = {cfg.scoring.tau:.2f}). Wrote {out / 'sweep.md'}"
    )


@app.command()
def benchmark(
    seeds: Annotated[
        list[int] | None, typer.Option("--seed", "-s", help="Seed to include (repeatable).")
    ] = None,
    out: OutOpt = Path("out"),
    config: ConfigOpt = None,
) -> None:
    """Robustness: evaluate the default detector on held-out generator seeds."""
    cfg = _load_cfg(config)
    chosen = seeds or list(HELD_OUT_SEEDS)
    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), console=console
    ) as progress:
        task = progress.add_task("Benchmarking", total=len(chosen))

        def tick(seed: int) -> None:
            progress.update(task, description=f"Seed {seed}")

        rows = run_benchmark(cfg, chosen, progress=tick)
        progress.update(task, completed=len(chosen))
    paths = write_benchmark(rows, out)
    table = Table(title="Held-out seed benchmark", header_style="bold cyan")
    for col in ("Seed", "Precision", "Recall", "F1", "Worst campaign recall", "Hard-neg FP"):
        table.add_column(col, justify="right")
    for r in rows:
        worst = min(v for k, v in r.items() if k.startswith("recall_"))
        table.add_row(
            str(r["seed"]),
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['f1']:.3f}",
            f"{worst:.3f}",
            f"{r['hard_negative_fp']}/{r['hard_negative_accounts']}",
        )
    console.print(table)
    s = summarize(rows)
    console.print(
        f"Mean F1 [bold]{s['mean_f1']:.3f}[/bold] (min {s['min_f1']:.3f}) → {paths['md']}"
    )


@app.command()
def validate(data: DataOpt = Path("data/demo")) -> None:
    """Check a dataset directory against the schema before analysing it."""
    try:
        ds = read_dataset(data)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(code=1) from exc
    issues, stats = check_dataset(ds)
    table = Table(title=f"Dataset {data}", header_style="bold cyan")
    table.add_column("Property")
    table.add_column("Value", justify="right")
    for k, v in stats.items():
        table.add_row(
            k.replace("_", " "),
            f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v),
        )
    console.print(table)
    for issue in issues:
        color = "red" if issue.level == "error" else "yellow"
        console.print(f"[{color}]{issue.level}[/{color}]: {issue.message}")
    errors = [i for i in issues if i.level == "error"]
    if errors:
        raise typer.Exit(code=1)
    console.print(f"[green]✓[/green] schema OK ({len(issues)} warning(s))")


if __name__ == "__main__":  # pragma: no cover
    app()
