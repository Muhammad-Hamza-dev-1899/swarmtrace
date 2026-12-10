"""Robustness benchmark: evaluate the detector on many generator seeds.

The default thresholds were tuned on seeds 1-5 and 42. Running the benchmark on other seeds
measures how well they transfer to worlds the tuning never saw.
"""

from __future__ import annotations

import statistics
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from swarmtrace.config import Config, with_overrides
from swarmtrace.evaluate import account_metrics
from swarmtrace.generate import generate_to_dir
from swarmtrace.io import read_dataset, write_json
from swarmtrace.pipeline import detect

HELD_OUT_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)


def run_benchmark(
    cfg: Config,
    seeds: Iterable[int] = HELD_OUT_SEEDS,
    progress: Callable[[int], None] | None = None,
) -> list[dict[str, Any]]:
    """Generate, detect and score one world per seed; return one metrics row per seed."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        if progress:
            progress(seed)
        scfg = with_overrides(cfg, generator={"seed": int(seed)})
        with tempfile.TemporaryDirectory() as tmp:
            generate_to_dir(scfg.generator, tmp)
            ds = read_dataset(tmp)
        result = detect(ds, scfg, with_cards=False)
        m = account_metrics(result.flagged_accounts, ds.ground_truth)
        hn = m["hard_negatives"]
        rows.append(
            {
                "seed": int(seed),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                **{f"recall_{k}": v["recall"] for k, v in m["per_campaign_recall"].items()},
                "hard_negative_fp": hn["false_positives"],
                "hard_negative_accounts": hn["accounts"],
                "flagged_clusters": len(result.flagged_clusters),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean / min / max F1 and the worst per-campaign recall across seeds."""
    f1 = [r["f1"] for r in rows]
    recalls = [v for r in rows for k, v in r.items() if k.startswith("recall_")]
    return {
        "seeds": len(rows),
        "mean_f1": round(statistics.mean(f1), 4),
        "min_f1": round(min(f1), 4),
        "max_f1": round(max(f1), 4),
        "std_f1": round(statistics.pstdev(f1), 4),
        "worst_campaign_recall": round(min(recalls), 4),
        "max_hard_negative_fp": max(r["hard_negative_fp"] for r in rows),
    }


def benchmark_markdown(rows: list[dict[str, Any]]) -> str:
    """Markdown table plus a one-line summary."""
    lines = [
        "| Seed | Precision | Recall | F1 | Amplifier | Copypasta | Hashtag hijack | Hard-neg FP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} "
            f"| {r['recall_amplifier']:.3f} | {r['recall_copypasta']:.3f} "
            f"| {r['recall_hashtag_hijack']:.3f} "
            f"| {r['hard_negative_fp']}/{r['hard_negative_accounts']} |"
        )
    s = summarize(rows)
    lines.append(
        f"\nMean F1 over {s['seeds']} seeds: **{s['mean_f1']:.3f}** "
        f"(min {s['min_f1']:.3f}, max {s['max_f1']:.3f}); worst per-campaign recall "
        f"{s['worst_campaign_recall']:.3f}; at most {s['max_hard_negative_fp']} hard-negative "
        "false positives per seed."
    )
    return "\n".join(lines) + "\n"


def write_benchmark(rows: list[dict[str, Any]], out_dir: str | Path) -> dict[str, Path]:
    """Write ``benchmark.json`` and ``benchmark.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "benchmark.json", "md": out / "benchmark.md"}
    write_json({"summary": summarize(rows), "seeds": rows}, paths["json"])
    paths["md"].write_text(benchmark_markdown(rows), encoding="utf-8")
    return paths
