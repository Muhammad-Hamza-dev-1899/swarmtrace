"""Detection end to end: hard negatives, acceptance metrics, evidence cards, determinism."""

from __future__ import annotations

import json
import time

import pandas as pd

from swarmtrace.config import GeneratorConfig, load_config
from swarmtrace.evaluate import ablation_markdown, account_metrics, evaluate
from swarmtrace.generate import generate_dataset
from swarmtrace.pipeline import detect
from swarmtrace.schema import PLANTED_CAMPAIGNS
from tests.conftest import REPO


def test_spike_only_world_flags_nothing() -> None:
    """A world with a breaking-news spike and power users but no campaigns: no flags."""
    gen = GeneratorConfig(
        seed=9,
        n_organic=900,
        n_spike=300,
        n_power_users=20,
        n_amplifier=0,
        n_copypasta=0,
        n_hijack=0,
        hijack_organic_adopters=0,
    )
    ds = generate_dataset(gen)
    result = detect(ds, load_config(REPO / "config" / "default.yaml"))
    assert result.flagged_clusters == []


def test_default_seed_meets_acceptance(default_run) -> None:
    ds, _, result = default_run
    m = account_metrics(result.flagged_accounts, ds.ground_truth)
    assert m["f1"] >= 0.85
    for camp in PLANTED_CAMPAIGNS:
        assert m["per_campaign_recall"][camp]["recall"] >= 0.8, camp
    hn = m["hard_negatives"]
    assert hn["false_positives"] <= 0.05 * hn["accounts"]


def test_detector_never_sees_ground_truth(default_run) -> None:
    ds, cfg, result = default_run
    shuffled = ds.ground_truth.copy()
    shuffled["campaign"] = "organic"  # labels must not influence detection
    ds2 = type(ds)(accounts=ds.accounts, posts=ds.posts, ground_truth=shuffled)
    again = detect(ds2, cfg, signals=result.signals, with_cards=False)
    assert again.flagged_accounts == result.flagged_accounts


def test_detection_is_deterministic(default_run) -> None:
    ds, cfg, result = default_run
    again = detect(ds, cfg, signals=result.signals, with_cards=False)
    assert [c.members for c in again.clusters] == [c.members for c in result.clusters]


def test_evidence_cards_are_complete(default_run) -> None:
    _, cfg, result = default_run
    assert result.cards, "expected flagged clusters on the default seed"
    for card in result.cards:
        d = card.to_dict()
        json.dumps(d)
        assert d["size"] >= cfg.scoring.min_size
        assert d["score"] >= cfg.scoring.tau
        assert len(d["example_posts"]) == 3
        assert d["members"] and len(d["members"]) == d["size"]
        assert d["top_signals"][-1]["signal"] == "profile"
        assert any(s["signal"] != "profile" for s in d["top_signals"])
        assert f"Cluster {d['cluster_id']}" in d["summary"]
        assert any(ch.isdigit() for ch in d["top_signals"][0]["headline"])


def test_evaluate_writes_artifacts(default_run, tmp_path) -> None:
    ds, cfg, result = default_run
    t0 = time.perf_counter()
    m = evaluate(ds, cfg, out_dir=tmp_path, result=result)
    assert time.perf_counter() - t0 < 30
    assert (tmp_path / "metrics.json").exists()
    md = (tmp_path / "ablation.md").read_text()
    assert md == ablation_markdown(m["ablation"])
    variants = {r["variant"] for r in m["ablation"]}
    assert {"all signals", "temporal only", "without entities", "without profile"} <= variants
    rows = pd.DataFrame(m["ablation"]).set_index("variant")
    assert rows.loc["all signals", "f1"] >= rows.drop(index="all signals")["f1"].max() - 1e-9
