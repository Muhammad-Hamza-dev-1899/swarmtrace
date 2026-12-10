# Data format

SwarmTrace reads a directory of UTF-8 CSV files. The generator writes exactly this layout, and
you can point every command at your own export as long as it follows the same columns.

```
my-data/
├── accounts.csv        # required
├── posts.csv           # required
└── ground_truth.csv    # optional: only for evaluate / sweep / benchmark
```

Check a directory before analysing it:

```bash
swarmtrace validate --data my-data
```

`validate` exits with code 1 on errors (duplicate ids, negative counts, unknown campaign
labels) and prints warnings for things worth a look: reposts of posts outside the export,
reposts timestamped before their original, empty texts, silent accounts, unlabelled accounts.

## `accounts.csv`

| Column | Type | Example | Notes |
|---|---|---|---|
| `account_id` | string | `a00001` | Unique. |
| `username` | string | `rayan.n` | Handle without `@`; used by the username-pattern component. |
| `display_name` | string | `Rayan U.` | Shown in reports only. |
| `created_at` | ISO-8601 UTC | `2021-07-14T19:24:43Z` | Drives the creation-burst and account-age components. |
| `followers` | int ≥ 0 | `77` | |
| `following` | int ≥ 0 | `154` | Follower ratio = `(followers+1)/(following+1)`. |
| `bio` | string | `Living in Kestrel Bay.` | May be empty. |
| `default_profile_image` | bool | `False` | `True`/`False`. |

## `posts.csv`

| Column | Type | Example | Notes |
|---|---|---|---|
| `post_id` | string | `p000001` | Unique. |
| `account_id` | string | `a00733` | Must exist in `accounts.csv`. |
| `timestamp` | ISO-8601 UTC | `2026-03-01T00:03:44Z` | Second resolution is enough. |
| `text` | string | `Quick note: …` | Original text; for reposts it may be empty. |
| `hashtags` | space-separated | `#MBSEResults #KestrelWater` | Case-insensitive for entity matching. |
| `urls` | space-separated | `https://marhaventimes.example/…` | Matched exactly. |
| `repost_of` | string | `p000123` | Empty for originals; the reposted `post_id` otherwise. |

Hashtags and URLs are separate columns, so your own extraction (URL unshortening, hashtag
normalisation) stays under your control. The text signal strips URLs, mentions, emoji and
punctuation itself.

## `ground_truth.csv` (optional)

| Column | Values | Notes |
|---|---|---|
| `account_id` | | Every account should appear once. |
| `campaign` | `organic`, `amplifier`, `copypasta`, `hashtag_hijack` | The label used for P/R/F1 and per-campaign recall. |
| `cohort` | `normal`, `breaking_news_spike`, `power_user`, `amplified_seed`, `hashtag_adopter`, `campaign` | Organic sub-populations, used to count false positives among hard negatives. |

The detector **never** reads this file. `read_dataset` loads it, and `Dataset.without_ground_truth()`
strips it before detection. A test checks that shuffling the labels leaves detection unchanged.

## Outputs (`out/`)

| File | Written by | Contents |
|---|---|---|
| `edges.parquet` | `analyze`, `run-all` | Every signal edge with `temporal`, `content`, `entities`, `fused` weights. |
| `clusters.json` | `analyze`, `run-all` | All Louvain clusters with score components and flag status. |
| `evidence_cards.json` | `analyze`, `run-all` | Evidence card per flagged cluster (see the [README](../README.md#sample-evidence-card)). |
| `profiles.csv` | `analyze`, `run-all` | Profile score and its five components per account. |
| `metrics.json` | `evaluate`, `run-all` | P/R/F1, per-campaign recall, hard negatives, cluster purity, ablation, sweeps. |
| `ablation.md` / `.json` | `evaluate`, `run-all` | Signal ablation table. |
| `sweep.md` / `.json` | `evaluate`, `sweep`, `run-all` | Metrics across τ and edge thresholds, plus the stable τ range. |
| `benchmark.md` / `.json` | `benchmark` | Held-out seed robustness. |
| `evidence_cards.md` | `export`, `run-all` | Analyst briefing in Markdown. |
| `graph.gexf` / `graph.graphml` | `export` (`run-all` writes GEXF) | Thresholded graph with `cluster`, `flagged`, `profile` node attributes and per-signal edge weights. |
| `report.html` | `report`, `run-all` | Self-contained offline HTML report. |

### Opening the graph in Gephi

1. *File → Open* `out/graph.gexf`.
2. *Appearance → Nodes → Partition → cluster* to colour by community, or **flagged** to
   highlight flagged accounts.
3. *Layout → ForceAtlas 2*, with edge weight influence set to 1.
4. Filter edges by `temporal`, `content` or `entities` to see which signal holds a cluster
   together.
