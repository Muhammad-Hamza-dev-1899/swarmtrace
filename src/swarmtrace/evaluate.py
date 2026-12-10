"""Evaluation against planted ground truth: P/R/F1, per-campaign recall, ablation.

This is the only module (besides the dashboard's evaluation tab) that reads
``ground_truth.csv``. Detection always runs on a copy of the dataset without labels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from swarmtrace.config import Config, with_overrides
from swarmtrace.io import write_json
from swarmtrace.pipeline import DetectionResult, detect
from swarmtrace.schema import HARD_NEGATIVE_COHORTS, PLANTED_CAMPAIGNS, Dataset
from swarmtrace.signals import EDGE_SIGNALS, SignalBundle

PROFILE_BASELINE_THRESHOLD = 0.5


def account_metrics(flagged: set[str], ground_truth: pd.DataFrame) -> dict[str, Any]:
    """Account-level metrics for a set of flagged accounts.

    A positive is any account in a planted campaign; an account is predicted positive when it
    belongs to any flagged cluster.
    """
    gt = ground_truth.copy()
    gt["flagged"] = gt["account_id"].isin(flagged)
    gt["positive"] = gt["campaign"] != "organic"
    tp = int((gt["flagged"] & gt["positive"]).sum())
    fp = int((gt["flagged"] & ~gt["positive"]).sum())
    fn = int((~gt["flagged"] & gt["positive"]).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    per_campaign: dict[str, dict[str, Any]] = {}
    for camp in PLANTED_CAMPAIGNS:
        sub = gt[gt["campaign"] == camp]
        detected = int(sub["flagged"].sum())
        per_campaign[camp] = {
            "accounts": len(sub),
            "detected": detected,
            "recall": round(detected / len(sub), 4) if len(sub) else 0.0,
        }

    cohorts: dict[str, dict[str, Any]] = {}
    for cohort, sub in gt[gt["campaign"] == "organic"].groupby("cohort"):
        n_flag = int(sub["flagged"].sum())
        cohorts[str(cohort)] = {
            "accounts": len(sub),
            "flagged": n_flag,
            "rate": round(n_flag / len(sub), 4) if len(sub) else 0.0,
        }
    hn = gt[gt["cohort"].isin(HARD_NEGATIVE_COHORTS)]
    hn_fp = int(hn["flagged"].sum())
    return {
        "accounts": len(gt),
        "positives": int(gt["positive"].sum()),
        "flagged_accounts": int(gt["flagged"].sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_campaign_recall": per_campaign,
        "hard_negatives": {
            "accounts": len(hn),
            "false_positives": hn_fp,
            "fp_rate": round(hn_fp / len(hn), 4) if len(hn) else 0.0,
            "by_cohort": {c: cohorts.get(c, {}) for c in HARD_NEGATIVE_COHORTS},
        },
        "organic_cohorts": cohorts,
    }


def cluster_purity(result: DetectionResult, ground_truth: pd.DataFrame) -> list[dict[str, Any]]:
    """Majority campaign and purity of each flagged cluster (for analysis only)."""
    camp = ground_truth.set_index("account_id")["campaign"].to_dict()
    rows = []
    for c in result.flagged_clusters:
        labels = pd.Series([camp.get(m, "organic") for m in c.members]).value_counts()
        rows.append(
            {
                "cluster_id": c.cluster_id,
                "size": c.size,
                "score": c.score,
                "majority": str(labels.index[0]),
                "purity": round(float(labels.iloc[0] / c.size), 4),
                "composition": {str(k): int(v) for k, v in labels.items()},
            }
        )
    return rows


@dataclass
class Variant:
    """One ablation configuration."""

    name: str
    active: tuple[str, ...]
    use_profile: bool = True


def ablation_variants() -> list[Variant]:
    """All signals, each edge signal alone, each removed, and profile removed."""
    variants = [Variant("all signals", EDGE_SIGNALS)]
    for s in EDGE_SIGNALS:
        variants.append(Variant(f"{s} only", (s,), use_profile=False))
    for s in EDGE_SIGNALS:
        variants.append(Variant(f"without {s}", tuple(x for x in EDGE_SIGNALS if x != s)))
    variants.append(Variant("without profile", EDGE_SIGNALS, use_profile=False))
    return variants


def run_ablation(
    ds: Dataset, cfg: Config, signals: SignalBundle, ground_truth: pd.DataFrame
) -> list[dict[str, Any]]:
    """Re-run fusion/clustering/scoring per variant (signals are computed once and reused).

    Removing the profile signal sets its scoring weight to zero. A non-graph baseline that flags
    every account with profile suspicion >= 0.5 is appended for comparison.
    """
    rows: list[dict[str, Any]] = []
    for v in ablation_variants():
        vcfg = cfg if v.use_profile else with_overrides(cfg, scoring={"weights": {"profile": 0.0}})
        res = detect(ds, vcfg, signals=signals, active=v.active, with_cards=False)
        m = account_metrics(res.flagged_accounts, ground_truth)
        rows.append(
            _ablation_row(
                v.name,
                ", ".join(v.active) + (" + profile" if v.use_profile else ""),
                m,
                len(res.flagged_clusters),
            )
        )
    prof = signals.profile
    flagged = set(prof.loc[prof["profile"] >= PROFILE_BASELINE_THRESHOLD, "account_id"])
    m = account_metrics(flagged, ground_truth)
    rows.append(
        _ablation_row(
            "profile baseline (no graph)", f"profile >= {PROFILE_BASELINE_THRESHOLD}", m, 0
        )
    )
    return rows


def _ablation_row(name: str, signals: str, m: dict[str, Any], n_clusters: int) -> dict[str, Any]:
    return {
        "variant": name,
        "signals": signals,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "recall_amplifier": m["per_campaign_recall"]["amplifier"]["recall"],
        "recall_copypasta": m["per_campaign_recall"]["copypasta"]["recall"],
        "recall_hashtag_hijack": m["per_campaign_recall"]["hashtag_hijack"]["recall"],
        "hard_negative_fp": m["hard_negatives"]["false_positives"],
        "flagged_clusters": n_clusters,
    }


def ablation_markdown(rows: list[dict[str, Any]]) -> str:
    """Render ablation rows as a GitHub-flavoured markdown table."""
    header = (
        "| Variant | Precision | Recall | F1 | Recall amplifier | Recall copypasta "
        "| Recall hashtag_hijack | Hard-neg FP | Flagged clusters |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [
        f"| {r['variant']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} "
        f"| {r['recall_amplifier']:.3f} | {r['recall_copypasta']:.3f} "
        f"| {r['recall_hashtag_hijack']:.3f} | {r['hard_negative_fp']} "
        f"| {r['flagged_clusters']} |"
        for r in rows
    ]
    return header + "\n".join(lines) + "\n"


DEFAULT_TAUS: tuple[float, ...] = tuple(round(0.10 + 0.02 * i, 2) for i in range(41))
DEFAULT_EDGE_THRESHOLDS: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def _sweep_row(param: str, value: float, m: dict[str, Any], n_clusters: int) -> dict[str, Any]:
    return {
        "param": param,
        "value": value,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "hard_negative_fp": m["hard_negatives"]["false_positives"],
        "flagged_clusters": n_clusters,
    }


def tau_sweep(
    result: DetectionResult,
    cfg: Config,
    ground_truth: pd.DataFrame,
    taus: tuple[float, ...] = DEFAULT_TAUS,
) -> list[dict[str, Any]]:
    """Metrics as the cluster-score threshold τ varies (clusters are fixed, so this is cheap)."""
    rows = []
    for tau in taus:
        flagged = [c for c in result.clusters if c.size >= cfg.scoring.min_size and c.score >= tau]
        accounts = {m for c in flagged for m in c.members}
        rows.append(_sweep_row("tau", tau, account_metrics(accounts, ground_truth), len(flagged)))
    return rows


def edge_threshold_sweep(
    ds: Dataset,
    cfg: Config,
    signals: SignalBundle,
    ground_truth: pd.DataFrame,
    thresholds: tuple[float, ...] = DEFAULT_EDGE_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Metrics as the fused-edge threshold varies (re-clusters for every value)."""
    rows = []
    for thr in thresholds:
        vcfg = with_overrides(cfg, graph={"edge_threshold": thr})
        res = detect(ds, vcfg, signals=signals, with_cards=False)
        m = account_metrics(res.flagged_accounts, ground_truth)
        rows.append(_sweep_row("edge_threshold", thr, m, len(res.flagged_clusters)))
    return rows


def sweep_markdown(tau_rows: list[dict[str, Any]], edge_rows: list[dict[str, Any]]) -> str:
    """Render both sweeps as Markdown tables (τ shown every 0.1 for brevity)."""

    def table(rows: list[dict[str, Any]], title: str) -> str:
        head = (
            f"### {title}\n\n| Value | Precision | Recall | F1 | Hard-neg FP | Flagged clusters |\n"
            "|---:|---:|---:|---:|---:|---:|\n"
        )
        body = "\n".join(
            f"| {r['value']:.2f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} "
            f"| {r['hard_negative_fp']} | {r['flagged_clusters']} |"
            for r in rows
        )
        return head + body + "\n"

    coarse = [r for r in tau_rows if abs(r["value"] * 10 - round(r["value"] * 10)) < 1e-9]
    return table(coarse, "Cluster-score threshold τ") + "\n" + table(edge_rows, "Edge threshold")


def stable_tau_range(rows: list[dict[str, Any]], tolerance: float = 0.01) -> tuple[float, float]:
    """Widest contiguous τ interval whose F1 is within ``tolerance`` of the best F1."""
    best = max(r["f1"] for r in rows)
    good = [r["f1"] >= best - tolerance for r in rows]
    best_span, span_start = (rows[0]["value"], rows[0]["value"]), None
    width = -1.0
    for i, ok in enumerate([*good, False]):
        if ok and span_start is None:
            span_start = i
        elif not ok and span_start is not None:
            lo, hi = rows[span_start]["value"], rows[i - 1]["value"]
            if hi - lo > width:
                width, best_span = hi - lo, (lo, hi)
            span_start = None
    return best_span


def evaluate(
    ds: Dataset,
    cfg: Config,
    out_dir: str | Path | None = None,
    signals: SignalBundle | None = None,
    result: DetectionResult | None = None,
    with_ablation: bool = True,
    with_sweep: bool = True,
) -> dict[str, Any]:
    """Evaluate detection on a labelled dataset and optionally write the artefacts.

    Writes ``metrics.json``, ``ablation.md``/``.json`` and ``sweep.md``/``.json`` into
    ``out_dir``.
    """
    if ds.ground_truth is None:
        raise ValueError("Evaluation needs ground_truth.csv in the data directory")
    gt = ds.ground_truth
    t0 = time.perf_counter()
    if result is None:
        result = detect(ds, cfg, signals=signals, with_cards=False)
    signals = result.signals
    metrics = account_metrics(result.flagged_accounts, gt)
    metrics["flagged_clusters"] = len(result.flagged_clusters)
    metrics["clusters_total"] = len(result.clusters)
    metrics["cluster_purity"] = cluster_purity(result, gt)
    metrics["dataset"] = {"accounts": ds.n_accounts, "posts": ds.n_posts}
    metrics["config"] = {
        "graph": cfg.graph.__dict__,
        "scoring": cfg.scoring.__dict__,
    }
    rows: list[dict[str, Any]] = []
    if with_ablation:
        rows = run_ablation(ds, cfg, signals, gt)
        metrics["ablation"] = rows
    sweep: dict[str, Any] = {}
    if with_sweep:
        sweep = {
            "tau": tau_sweep(result, cfg, gt),
            "edge_threshold": edge_threshold_sweep(ds, cfg, signals, gt),
        }
        lo, hi = stable_tau_range(sweep["tau"])
        sweep["stable_tau_range"] = [lo, hi]
        metrics["sweep"] = sweep
    metrics["evaluation_seconds"] = round(time.perf_counter() - t0, 3)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_json(metrics, out / "metrics.json")
        if with_ablation:
            write_json(rows, out / "ablation.json")
            (out / "ablation.md").write_text(ablation_markdown(rows), encoding="utf-8")
        if with_sweep:
            write_json(sweep, out / "sweep.json")
            (out / "sweep.md").write_text(
                sweep_markdown(sweep["tau"], sweep["edge_threshold"]), encoding="utf-8"
            )
    return metrics
