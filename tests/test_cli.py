"""CLI smoke tests via Typer's CliRunner (small world for speed)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from swarmtrace.cli import app

runner = CliRunner()


def _small_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "small.yaml"
    cfg.write_text(
        "generator:\n  n_organic: 500\n  n_spike: 100\n  n_power_users: 8\n", encoding="utf-8"
    )
    return cfg


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "swarmtrace" in result.stdout


def test_generate_analyze_evaluate_report(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    data, out = tmp_path / "data", tmp_path / "out"
    r = runner.invoke(app, ["generate", "--seed", "42", "--out", str(data), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    assert (data / "posts.csv").exists()

    r = runner.invoke(app, ["analyze", "--data", str(data), "--out", str(out), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    for name in ("edges.parquet", "clusters.json", "evidence_cards.json"):
        assert (out / name).exists()

    r = runner.invoke(app, ["evaluate", "--data", str(data), "--out", str(out), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    metrics = json.loads((out / "metrics.json").read_text())
    assert 0.0 <= metrics["f1"] <= 1.0
    assert (out / "ablation.md").exists()

    r = runner.invoke(app, ["report", "--data", str(data), "--out", str(out), "-c", str(cfg)])
    assert r.exit_code == 0, r.stdout
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "SwarmTrace" in html and "vis.Network" in html
    assert "cdn.jsdelivr.net" not in html and "cdnjs.cloudflare.com" not in html


def test_run_all(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    data, out = tmp_path / "d", tmp_path / "o"
    r = runner.invoke(
        app, ["run-all", "--seed", "7", "--data", str(data), "--out", str(out), "-c", str(cfg)]
    )
    assert r.exit_code == 0, r.stdout
    for name in ("metrics.json", "ablation.md", "evidence_cards.json", "report.html"):
        assert (out / name).exists(), name
