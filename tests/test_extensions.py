"""Tests for the analyst extensions: explain, export, sweeps, benchmark and validation."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest
from typer.testing import CliRunner

from swarmtrace.benchmark import benchmark_markdown, run_benchmark, summarize
from swarmtrace.cli import app
from swarmtrace.config import with_overrides
from swarmtrace.evaluate import edge_threshold_sweep, stable_tau_range, tau_sweep
from swarmtrace.explain import explain_account, links_frame
from swarmtrace.export import briefing_markdown, export_graph
from swarmtrace.schema import Dataset, check_dataset

runner = CliRunner()


# ----------------------------------------------------------------------------- explain
def test_explain_flagged_account(default_run) -> None:
    ds, cfg, result = default_run
    member = result.cards[0].members[0]
    e = explain_account(member, ds, result, cfg, top_k=5)
    assert e.cluster_flagged and e.cluster_id == result.cards[0].cluster_id
    assert e.links and len(e.links) <= 5
    assert e.links == sorted(e.links, key=lambda link: -link.fused)
    assert all(link.in_graph == (link.fused >= cfg.graph.edge_threshold) for link in e.links)
    assert "flagged cluster" in e.summary and member in e.summary
    assert set(links_frame(e).columns) >= {"partner", "fused", "temporal", "content"}
    json.dumps(e.to_dict())


def test_explain_unclustered_account(default_run) -> None:
    ds, cfg, result = default_run
    outside = sorted(set(ds.accounts["account_id"]) - set(result.graph.nodes))[0]
    e = explain_account(outside, ds, result, cfg)
    assert e.cluster_id is None and not e.cluster_flagged
    assert "not part of any cluster" in e.summary


def test_explain_unknown_account(default_run) -> None:
    ds, cfg, result = default_run
    with pytest.raises(KeyError):
        explain_account("does-not-exist", ds, result, cfg)


# ----------------------------------------------------------------------------- export
def test_briefing_markdown(default_run) -> None:
    ds, cfg, result = default_run
    md = briefing_markdown(result, ds, cfg, data_dir="data/demo")
    assert md.startswith("# SwarmTrace analyst briefing")
    assert "coordination, not attribution" in md
    for card in result.cards:
        assert f"## Cluster {card.cluster_id}: {card.pattern}" in md
        assert card.members[0] in md


@pytest.mark.parametrize("fmt", ["gexf", "graphml"])
def test_graph_export_roundtrip(default_run, tmp_path: Path, fmt: str) -> None:
    ds, _, result = default_run
    path = export_graph(result, ds, tmp_path / f"g.{fmt}", fmt)
    g = nx.read_gexf(path) if fmt == "gexf" else nx.read_graphml(path)
    assert g.number_of_nodes() == result.graph.number_of_nodes()
    assert g.number_of_edges() == result.graph.number_of_edges()
    flagged = {n for n, d in g.nodes(data=True) if d["flagged"] in (True, "true", "True")}
    assert flagged == result.flagged_accounts


def test_graph_export_rejects_unknown_format(default_run, tmp_path: Path) -> None:
    ds, _, result = default_run
    with pytest.raises(ValueError):
        export_graph(result, ds, tmp_path / "g.xyz", "xyz")


# ----------------------------------------------------------------------------- sweeps
def test_tau_sweep_shape(default_run) -> None:
    ds, cfg, result = default_run
    rows = tau_sweep(result, cfg, ds.ground_truth)
    flagged = [r["flagged_clusters"] for r in rows]
    assert flagged == sorted(flagged, reverse=True)  # raising τ never flags more clusters
    at_cfg = min(rows, key=lambda r: abs(r["value"] - cfg.scoring.tau))
    lo, hi = stable_tau_range(rows)
    assert lo <= at_cfg["value"] <= hi
    assert rows[-1]["value"] > rows[0]["value"]


def test_edge_threshold_sweep(default_run) -> None:
    ds, cfg, result = default_run
    rows = edge_threshold_sweep(ds, cfg, result.signals, ds.ground_truth, thresholds=(0.15, 0.6))
    assert [r["value"] for r in rows] == [0.15, 0.6]
    assert rows[0]["f1"] >= rows[1]["f1"]


def test_stable_tau_range_picks_widest_plateau() -> None:
    rows = [
        {"value": v, "f1": f}
        for v, f in [
            (0.1, 0.5),
            (0.2, 0.9),
            (0.3, 0.95),
            (0.4, 0.95),
            (0.5, 0.95),
            (0.6, 0.2),
            (0.7, 0.95),
        ]
    ]
    assert stable_tau_range(rows) == (0.3, 0.5)


# ----------------------------------------------------------------------------- benchmark
def test_benchmark_small_world() -> None:
    from swarmtrace.config import Config

    cfg = with_overrides(Config(), generator={"n_organic": 400, "n_spike": 80, "n_power_users": 6})
    rows = run_benchmark(cfg, seeds=[3])
    assert rows[0]["seed"] == 3 and 0.0 <= rows[0]["f1"] <= 1.0
    s = summarize(rows)
    assert s["seeds"] == 1 and s["mean_f1"] == rows[0]["f1"]
    assert "| 3 |" in benchmark_markdown(rows)


# ----------------------------------------------------------------------------- validation
def test_check_dataset_clean_sample() -> None:
    from swarmtrace.io import read_dataset
    from tests.conftest import REPO

    issues, stats = check_dataset(read_dataset(REPO / "data" / "sample"))
    assert [i for i in issues if i.level == "error"] == []
    assert stats["accounts"] == 1350 and stats["labelled"] is True


def test_check_dataset_finds_problems(default_run) -> None:
    ds, _, _ = default_run
    posts = ds.posts.copy()
    posts.loc[1, "post_id"] = posts.loc[0, "post_id"]  # duplicate id
    posts.loc[5, "repost_of"] = "p-missing"  # dangling repost
    accounts = ds.accounts.copy()
    accounts.loc[0, "followers"] = -1
    issues, _ = check_dataset(Dataset(accounts=accounts, posts=posts))
    text = " ".join(i.message for i in issues)
    assert "duplicate post_id" in text
    assert "negative follower" in text
    assert "not in posts.csv" in text


# ----------------------------------------------------------------------------- CLI
def _small(tmp_path: Path) -> tuple[Path, Path, Path]:
    cfg = tmp_path / "small.yaml"
    cfg.write_text("generator:\n  n_organic: 500\n  n_spike: 100\n  n_power_users: 8\n")
    data, out = tmp_path / "data", tmp_path / "out"
    r = runner.invoke(app, ["generate", "--seed", "42", "--out", str(data), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    return cfg, data, out


def test_cli_extensions(tmp_path: Path) -> None:
    cfg, data, out = _small(tmp_path)
    r = runner.invoke(app, ["validate", "--data", str(data)])
    assert r.exit_code == 0 and "schema OK" in r.stdout

    r = runner.invoke(app, ["export", "--data", str(data), "--out", str(out), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    for name in ("evidence_cards.md", "graph.gexf", "graph.graphml"):
        assert (out / name).exists(), name

    r = runner.invoke(app, ["sweep", "--data", str(data), "--out", str(out), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    sweep = json.loads((out / "sweep.json").read_text())
    assert sweep["tau"] and sweep["edge_threshold"] and len(sweep["stable_tau_range"]) == 2

    account = (data / "accounts.csv").read_text().splitlines()[1].split(",")[0]
    r = runner.invoke(app, ["explain", account, "--data", str(data), "-c", str(cfg), "--json"])
    assert r.exit_code == 0, r.stdout
    assert json.loads(r.stdout)["account_id"] == account

    r = runner.invoke(app, ["explain", "nope", "--data", str(data), "-c", str(cfg)])
    assert r.exit_code == 1

    r = runner.invoke(app, ["export", "--data", str(data), "--format", "pdf"])
    assert r.exit_code == 2


def test_cli_validate_missing_dir(tmp_path: Path) -> None:
    r = runner.invoke(app, ["validate", "--data", str(tmp_path / "missing")])
    assert r.exit_code == 1


def test_cli_benchmark(tmp_path: Path) -> None:
    cfg = tmp_path / "small.yaml"
    cfg.write_text("generator:\n  n_organic: 400\n  n_spike: 80\n  n_power_users: 6\n")
    r = runner.invoke(app, ["benchmark", "-s", "5", "--out", str(tmp_path), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    assert (tmp_path / "benchmark.md").exists()
    assert json.loads((tmp_path / "benchmark.json").read_text())["summary"]["seeds"] == 1
