# Evaluation

Every number on this page comes from a real run, so re-running the commands reproduces it
exactly (all randomness is seeded).

```bash
swarmtrace run-all --seed 42     # metrics.json, ablation.md, sweep.md
swarmtrace benchmark             # benchmark.md (held-out seeds 100-104)
```

## Protocol

- **Unit of evaluation: accounts.** An account is predicted positive if it belongs to a
  flagged cluster. Precision, recall and F1 treat all three planted campaigns as one positive
  class.
- **Per-campaign recall** is the share of each campaign's accounts that end up in any
  flagged cluster.
- **Hard negatives** are organic cohorts built to look like coordination: 300 accounts posting
  about one breaking-news event within hours, and 25 power users with 150–400 posts each. The
  acceptance criterion is at most 5% of them flagged.
- **Other organic cohorts** are tracked too: 30 organic accounts that adopt the hijack hashtag
  on their own, and the four "seed" accounts the amplifiers repost.
- **Cluster purity** lists the campaign composition of every flagged cluster.
- **No leakage.** Labels are stripped before detection, and a test checks that relabelling
  the ground truth leaves the detection output unchanged.

**Acceptance criteria**, enforced in CI: F1 ≥ 0.85, every campaign's recall ≥ 0.8, and
hard-negative FP rate ≤ 5%.

## Headline results (seed 42)

The world has 2,150 accounts and 33,291 posts. `run-all` took 10.4 s, including generation,
evaluation, sweeps and the report.

| Metric | Value |
|---|---:|
| Precision | **0.993** |
| Recall | **1.000** |
| F1 | **0.997** |
| Recall · amplifier | 1.000 (60/60) |
| Recall · copypasta | 1.000 (40/40) |
| Recall · hashtag_hijack | 1.000 (50/50) |
| Hard-negative false positives | **0 / 325**: spike 0/300, power users 0/25 |
| Organic hashtag adopters flagged | 0 / 30 |
| Flagged clusters / accounts | 3 / 151 (51 clusters in total) |

The one false positive is a normal organic account that Louvain attached to the amplifier
cluster.

## Held-out seeds

The parameters were tuned on seeds 1–5 and 42; seeds 100–104 were never looked at during
tuning.

| Seed | Precision | Recall | F1 | Amplifier | Copypasta | Hashtag hijack | Hard-neg FP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.943 | 1.000 | 0.971 | 1.000 | 1.000 | 1.000 | 2/325 |
| 101 | 0.925 | 0.993 | 0.958 | 1.000 | 1.000 | 0.980 | 1/325 |
| 102 | 0.974 | 1.000 | 0.987 | 1.000 | 1.000 | 1.000 | 1/325 |
| 103 | 0.961 | 0.993 | 0.977 | 1.000 | 1.000 | 0.980 | 0/325 |
| 104 | 0.962 | 1.000 | 0.980 | 1.000 | 1.000 | 1.000 | 0/325 |

Mean F1 over 5 seeds: **0.975** (min 0.958, max 0.987); worst per-campaign recall 0.980; at most 2 hard-negative false positives per seed.

Precision drops slightly on held-out seeds because a few organic accounts get attached to the
edge of a campaign cluster. Recall stays at or above 0.98 for every campaign.

## Ablation

Seed 42, from `out/ablation.md`.

Signals are computed once; fusion, clustering and scoring are re-run per variant. "Only" variants drop the profile term from the score.

| Variant | Precision | Recall | F1 | Recall amplifier | Recall copypasta | Recall hashtag_hijack | Hard-neg FP | Flagged clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all signals | 0.993 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 | 0 | 3 |
| temporal only | 1.000 | 0.467 | 0.636 | 1.000 | 0.250 | 0.000 | 0 | 3 |
| content only | 1.000 | 0.267 | 0.421 | 0.000 | 1.000 | 0.000 | 0 | 3 |
| entities only | 1.000 | 0.600 | 0.750 | 0.000 | 1.000 | 1.000 | 0 | 2 |
| without temporal | 1.000 | 0.600 | 0.750 | 0.000 | 1.000 | 1.000 | 0 | 2 |
| without content | 0.993 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 | 0 | 3 |
| without entities | 1.000 | 0.667 | 0.800 | 1.000 | 1.000 | 0.000 | 0 | 2 |
| without profile | 0.993 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 | 0 | 3 |
| profile baseline (no graph) | 1.000 | 0.507 | 0.673 | 0.783 | 0.725 | 0.000 | 0 | 0 |

How to read it:
- No single signal catches all three campaigns. Temporal finds the amplifiers, content finds the copypasta, and entities find the hijackers (and the copypasta, via its shared link).
- Removing entities loses the hijack campaign entirely; removing temporal loses the amplifiers.
- On this seed, content and profile are redundant with the other signals, but content is what produces the "near-identical text" evidence on copypasta cards.
- A profile-only baseline (flag anything with suspicion ≥ 0.5) reaches F1 0.673 and misses every hijacker, because those accounts look human.

## Threshold sensitivity

The τ sweep is cheap: clusters do not depend on τ, only the flag decision does. The
edge-threshold sweep re-clusters for every value.

### Cluster-score threshold τ (every 0.1; the JSON has steps of 0.02)

| Value | Precision | Recall | F1 | Hard-neg FP | Flagged clusters |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.664 | 1.000 | 0.798 | 41 | 9 |
| 0.20 | 0.664 | 1.000 | 0.798 | 41 | 9 |
| 0.30 | 0.993 | 1.000 | 0.997 | 0 | 3 |
| 0.40 | 0.993 | 1.000 | 0.997 | 0 | 3 |
| 0.50 | 0.990 | 0.667 | 0.797 | 0 | 2 |
| 0.60 | 0.990 | 0.667 | 0.797 | 0 | 2 |
| 0.70 | 0.990 | 0.667 | 0.797 | 0 | 2 |
| 0.80 | 0.984 | 0.400 | 0.569 | 0 | 1 |
| 0.90 | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Edge threshold (fused weight below which an edge is dropped)

| Value | Precision | Recall | F1 | Hard-neg FP | Flagged clusters |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.898 | 1.000 | 0.946 | 1 | 3 |
| 0.10 | 0.926 | 1.000 | 0.962 | 2 | 3 |
| 0.15 | 0.993 | 1.000 | 0.997 | 0 | 3 |
| 0.20 | 0.993 | 1.000 | 0.997 | 0 | 3 |
| 0.25 | 0.993 | 1.000 | 0.997 | 0 | 3 |
| 0.30 | 1.000 | 1.000 | 1.000 | 0 | 3 |
| 0.35 | 1.000 | 0.987 | 0.993 | 0 | 3 |
| 0.40 | 1.000 | 0.947 | 0.973 | 0 | 3 |
| 0.50 | 1.000 | 0.640 | 0.780 | 0 | 2 |

- F1 stays within 0.01 of its best for **τ between 0.28 and 0.48**. The configured τ = 0.38
  sits in the middle of that plateau, so small calibration shifts do not change the outcome.
- Below τ ≈ 0.28, six more clusters get flagged (nine in all), pulling in 41 hard-negative
  accounts, and precision falls to 0.66.
- Above τ ≈ 0.48, the hijack cluster (score 0.49) and then the others drop out one at a time.
- Edge thresholds from 0.15 to 0.30 give the same or better results; lower values let organic
  accounts join campaign clusters through weak links.

The dashboard's Evaluation tab draws the τ sweep live for the current slider settings.

## What these results do and do not show

- The campaigns were planted by code written alongside the detector, so these numbers show
  that the method separates *these* behaviours from realistic organic noise. They are not an
  estimate of performance on real platforms.
- The ablation shows *why* the fusion matters: each campaign type is caught by a different
  signal.
- Hard negatives, held-out seeds and the sweep exist to make overfitting visible. If a change
  improves seed 42 but hurts `swarmtrace benchmark`, it is overfitting.
