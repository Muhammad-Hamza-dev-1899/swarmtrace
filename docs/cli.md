# CLI reference

Installing the package adds a `swarmtrace` command. Every command accepts `--help`, and most
accept `--config/-c path.yaml`: a YAML file merged over [`config/default.yaml`](../config/default.yaml)
(only the keys you set change).

| Command | Purpose | Main outputs |
|---|---|---|
| [`run-all`](#run-all) | generate → analyze → evaluate → report → export | everything in `out/` |
| [`generate`](#generate) | synthetic world with planted campaigns | `accounts.csv`, `posts.csv`, `ground_truth.csv` |
| [`validate`](#validate) | schema and sanity checks | exit code 0/1 |
| [`analyze`](#analyze) | detection | `edges.parquet`, `clusters.json`, `evidence_cards.json`, `profiles.csv` |
| [`evaluate`](#evaluate) | metrics, ablation, sweeps | `metrics.json`, `ablation.md`, `sweep.md` |
| [`explain`](#explain) | why one account is (not) flagged | terminal panel or JSON |
| [`export`](#export) | analyst briefing and graph files | `evidence_cards.md`, `graph.gexf`, `graph.graphml` |
| [`sweep`](#sweep) | threshold sensitivity | `sweep.md`, `sweep.json` |
| [`benchmark`](#benchmark) | held-out seed robustness | `benchmark.md`, `benchmark.json` |
| [`report`](#report) | self-contained HTML report | `report.html` |

Defaults: `--data data/demo`, `--out out`.

## run-all

```bash
swarmtrace run-all --seed 42 [--data data/demo] [--out out] [-c my.yaml]
```

Generates a world, runs detection, then writes the evaluation (with ablation and sweeps), the
HTML report, the Markdown briefing and the GEXF graph. It prints a detection summary and a
metrics table, and takes about 10 s on a laptop CPU.

## generate

```bash
swarmtrace generate --seed 7 --out data/seed7 --n-organic 3000 --days 21
```

| Option | Meaning |
|---|---|
| `--seed` | Random seed (default 42). Same seed gives identical files. |
| `--n-organic`, `--n-amplifier`, `--n-copypasta`, `--n-hijack`, `--n-spike` | Population sizes. |
| `--days` | Observation window length. |

## validate

```bash
swarmtrace validate --data my-data
```

Prints dataset statistics plus any errors and warnings (see
[data format](data-format.md)). It exits with 1 if there are errors, so it can gate a pipeline.

## analyze

```bash
swarmtrace analyze --data data/demo --out out
```

Runs the four signals, fusion, Louvain and scoring, with a per-step progress display. It never
reads `ground_truth.csv`.

## evaluate

```bash
swarmtrace evaluate --data data/demo --out out [--no-ablation] [--no-sweep]
```

Needs `ground_truth.csv`. It writes `metrics.json` (P/R/F1, per-campaign recall, hard
negatives, cluster purity), plus `ablation.md`/`.json` and `sweep.md`/`.json` unless you
disable them.

## explain

```bash
swarmtrace explain a00840
swarmtrace explain a00840 --top 12 --json | jq '.links[0]'
```

Shows a summary panel, the profile components and the strongest links with per-signal
weights. Example (seed 42):

```
╭──────────────────── a00840 · @rayan_river90 · FLAGGED ─────────────────────╮
│ Account a00840 (@rayan_river90) belongs to flagged cluster 0 (61 accounts,  │
│ synchronised amplification, score 0.81). It has 8 graph link(s) among its   │
│ top 8; the strongest is to a01262 (fused 0.82, driven by the temporal       │
│ signal). Profile suspicion 0.08: no strong profile indicators. ...          │
╰─────────────────────────────────────────────────────────────────────────────╯
```

This account is one of the "repurposed" amplifiers: its profile looks ordinary, and only its
reposting behaviour gives it away. Unknown ids exit with code 1.

## export

```bash
swarmtrace export                # md + gexf + graphml
swarmtrace export --format md    # only the Markdown briefing
swarmtrace export -f gexf        # only Gephi
```

The briefing contains a summary table, then every evidence card with evidence bullets, a
shared-entity table, quoted example posts and a collapsible member list. It is ready to paste
into a ticket or wiki. The graph files carry `label`, `cluster`, `flagged` and `profile` on
nodes, and `weight`, `temporal`, `content` and `entities` on edges.

## sweep

```bash
swarmtrace sweep --data data/demo --out out
```

Prints P/R/F1 for τ from 0.10 to 0.90, marks the configured τ, reports the widest τ range where
F1 is within 0.01 of its best, and writes the edge-threshold sweep.

## benchmark

```bash
swarmtrace benchmark                 # seeds 100-104
swarmtrace benchmark -s 7 -s 8 -s 9  # custom seeds
```

Generates, detects and scores one world per seed, then prints a per-seed table and the mean,
min and max F1.

## report

```bash
swarmtrace report --data data/demo --out out
```

Writes `out/report.html`: KPI tiles, the interactive network (vis-network inlined, works
offline), every evidence card and, if `out/metrics.json` exists, the evaluation tables.

## Configuration example

```yaml
# strict.yaml: fewer, stronger clusters
graph:
  edge_threshold: 0.25
scoring:
  tau: 0.45
signals:
  temporal:
    window_seconds: 20
```

```bash
swarmtrace run-all -c strict.yaml
```
