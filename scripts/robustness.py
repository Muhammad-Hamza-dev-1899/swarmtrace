"""Evaluate the default detector on held-out generator seeds.

The detector's thresholds were tuned on seeds 1-5 and 42; this script measures how well they
transfer to seeds the tuning never saw.

Usage::

    python scripts/robustness.py --seeds 100 101 102 103 104 --out out/robustness.md
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from swarmtrace.config import load_config
from swarmtrace.evaluate import account_metrics
from swarmtrace.generate import generate_to_dir
from swarmtrace.io import read_dataset, write_json
from swarmtrace.pipeline import detect


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--out", type=Path, default=Path("out/robustness.md"))
    args = parser.parse_args()
    cfg = load_config()
    rows = []
    for seed in args.seeds:
        cfg.generator.seed = seed
        with tempfile.TemporaryDirectory() as tmp:
            generate_to_dir(cfg.generator, tmp)
            ds = read_dataset(tmp)
        m = account_metrics(detect(ds, cfg, with_cards=False).flagged_accounts, ds.ground_truth)
        rec = {k: v["recall"] for k, v in m["per_campaign_recall"].items()}
        hn = m["hard_negatives"]
        rows.append(
            {
                "seed": seed,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                **{f"recall_{k}": v for k, v in rec.items()},
                "hard_negative_fp": hn["false_positives"],
                "hard_negative_accounts": hn["accounts"],
            }
        )
        print(rows[-1])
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
    mean_f1 = sum(r["f1"] for r in rows) / len(rows)
    lines.append(f"\nMean F1 over {len(rows)} held-out seeds: **{mean_f1:.3f}**")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(rows, args.out.with_suffix(".json"))
    print(args.out.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
