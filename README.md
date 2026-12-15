<div align="center">

<img src="docs/img/banner.svg" alt="SwarmTrace: explainable detection of coordinated inauthentic behaviour" width="100%">

<h3>Find bot and sock-puppet networks, and show the analyst exactly why each one was flagged.</h3>

[![CI](https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/actions/workflows/ci.yml/badge.svg)](https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/actions/workflows/ci.yml)
[![Report](https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/actions/workflows/pages.yml/badge.svg)](https://Muhammad-Hamza-dev-1899.github.io/swarmtrace/)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-00a888)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Docker](https://img.shields.io/badge/docker-compose%20up-2496ed?logo=docker&logoColor=white)](docker-compose.yml)
[![F1 0.997](https://img.shields.io/badge/F1%20(seed%2042)-0.997-338ced)](docs/evaluation.md)
[![Held-out F1 0.975](https://img.shields.io/badge/held--out%20F1-0.975-338ced)](docs/evaluation.md#held-out-seeds)

[**Quickstart**](#quickstart) · [**Live report**](https://Muhammad-Hamza-dev-1899.github.io/swarmtrace/) · [**How it works**](docs/methodology.md) · [**Results**](docs/evaluation.md) · [**CLI**](docs/cli.md) · [**Contributing**](CONTRIBUTING.md)

<img src="docs/img/demo.gif" alt="Tour of the SwarmTrace dashboard: overview, network, evidence cards, account investigation, timeline and evaluation" width="92%">

</div>

---

SwarmTrace computes four **coordination signals** between accounts: synchronised actions,
near-duplicate text, shared rare links and hashtags, and mass-produced profiles. It fuses them
into a weighted account graph, finds communities with Louvain, and writes an **evidence card**
for every flagged cluster. A card is plain English generated from concrete numbers, so a
sentence like *"90% of member pairs reposted the same posts within 30 s"* traces back to a
computed value. A built-in synthetic world with **planted campaigns and hard negatives** makes
precision, recall and F1 measurable.

<table>
<tr>
<td width="33%" valign="top">

**🔍 Explainable by design**<br>
Every flag comes with numeric evidence, example posts and per-signal contributions, down to a
single account (`swarmtrace explain`).

</td>
<td width="33%" valign="top">

**🧪 Honestly evaluated**<br>
Planted campaigns, organic hard negatives, an ablation, threshold sweeps and held-out seeds,
all enforced in CI.

</td>
<td width="33%" valign="top">

**⚡ Fast and offline**<br>
LSH and inverted indexes instead of all-pairs comparison: the full pipeline runs in about 10 s
on a laptop CPU, deterministic and with no network access.

</td>
</tr>
</table>

## Contents

- [Why this matters](#why-this-matters)
- [Features](#features)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Results](#results)
- [Sample evidence card](#sample-evidence-card)
- [Investigate a single account](#investigate-a-single-account)
- [Dashboard, report and exports](#dashboard-report-and-exports)
- [Bring your own data](#bring-your-own-data)
- [Project structure](#project-structure)
- [Limitations & ethics](#limitations--ethics)
- [Roadmap](#roadmap) · [Contributing](#contributing) · [Citation](#citation) · [License](#license)

## Why this matters

Coordinated Inauthentic Behaviour is when groups of accounts, often automated or centrally
operated, pose as independent voices to make a narrative look bigger or more organic than it
is. It distorts what people think others believe and can drown out genuine local conversation.
Trust-and-safety and threat-intelligence analysts face huge volumes and must justify every
decision, so a detector that only outputs a score is hard to act on. SwarmTrace focuses on
**reviewable evidence** that an analyst can check quickly and challenge.

## Features

| | |
|---|---|
| **Four signals** | Temporal co-action (sliding 30 s windows) · near-duplicate text (char 5-gram MinHash LSH + exact Jaccard) · shared rare entities (IDF-weighted cosine) · profile suspicion (5 interpretable components) |
| **Graph + communities** | Weighted edge fusion, seeded Louvain, cluster scores built from edge weight, density, synchrony, profile and size |
| **Evidence cards** | Templated, numeric explanations with top entities, example posts and members, as JSON, Markdown and HTML |
| **Account explanations** | `swarmtrace explain <id>` and the dashboard's Investigate tab show the strongest links, broken down by signal |
| **Evaluation suite** | P/R/F1, per-campaign recall, hard-negative FP, cluster purity, signal ablation, τ and edge-threshold sweeps, held-out seed benchmark |
| **Interfaces** | Typer + rich CLI · Streamlit dashboard with live sliders · self-contained offline HTML report · GitHub Pages publishing |
| **Interop** | GEXF (Gephi) and GraphML (Cytoscape, yEd) graph export, a Markdown analyst briefing, Parquet edges |
| **Engineering** | Python 3.11/3.12 CI matrix · 43 tests · ruff · pre-commit · Docker (non-root, healthcheck) · Dependabot |

## Quickstart

**Docker (one line):** builds the image, generates the seed-42 demo data on first start and
serves the dashboard at <http://localhost:8501>.

```bash
docker compose up --build
```

**Local install (Python 3.11 or 3.12):**

```bash
git clone https://github.com/Muhammad-Hamza-dev-1899/swarmtrace.git && cd swarmtrace
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

swarmtrace run-all --seed 42          # generate → analyze → evaluate → report → export (~10 s)
streamlit run dashboard/app.py        # dashboard on :8501
```

No time to generate? A small seed-42 world is committed in [`data/sample/`](data/sample)
(1,350 accounts, 24.5k posts, 4.4 MB):

```bash
swarmtrace validate --data data/sample && swarmtrace evaluate --data data/sample
```

### CLI at a glance

| Command | What it does |
|---|---|
| `swarmtrace run-all` | End-to-end pipeline; writes every artefact to `out/` |
| `swarmtrace generate` | Synthetic world with planted campaigns and hard negatives |
| `swarmtrace validate` | Schema and sanity checks for your own CSVs |
| `swarmtrace analyze` | Detection → edges, clusters, evidence cards |
| `swarmtrace evaluate` | Metrics, ablation and threshold sweeps |
| `swarmtrace explain <id>` | Why one account is (or is not) flagged |
| `swarmtrace export` | Markdown briefing + GEXF / GraphML |
| `swarmtrace sweep` | Precision/recall/F1 across thresholds |
| `swarmtrace benchmark` | Robustness on held-out generator seeds |
| `swarmtrace report` | Self-contained HTML report |

Full options are in the [CLI reference](docs/cli.md). `make help` lists the developer shortcuts.

## How it works

```mermaid
flowchart LR
    G["Synthetic generator<br/>organic world + planted campaigns<br/>+ hard negatives"] -->|accounts.csv / posts.csv| S
    subgraph S [Coordination signals]
        T["Temporal co-action<br/>sliding 30 s windows"]
        C["Near-duplicate content<br/>char 5-gram MinHash LSH"]
        E["Shared rare entities<br/>IDF inverted index"]
        P["Profile suspicion<br/>per account"]
    end
    T --> F["Edge fusion<br/>w_t·T + w_c·C + w_e·E"]
    C --> F
    E --> F
    F --> L["Louvain communities<br/>(seeded)"]
    L --> K["Cluster scoring<br/>weight · density · sync · profile · size"]
    P --> K
    K --> V["Evidence cards<br/>(templated, numeric)"]
    V --> R["HTML report · Markdown briefing<br/>GEXF / GraphML"]
    V --> D["Streamlit dashboard<br/>+ account explanations"]
    G -. ground_truth.csv .-> X["Evaluation<br/>P / R / F1 · ablation<br/>sweeps · held-out seeds"]
    K --> X
```

| Signal | Intuition | Weight between accounts *a* and *b* |
|---|---|---|
| **Temporal** | Independent people rarely act on the same target in the same half-minute, again and again. | co-actions ÷ min(actions), at least 3 co-actions |
| **Content** | People describe events in their own words; operations post one script with cosmetic edits. | near-duplicate share × saturation (Jaccard ≥ 0.7) |
| **Entities** | Everyone uses the trending tag; repeatedly sharing *obscure* links suggests a shared playbook. | IDF-weighted cosine × min(1, shared/6) |
| **Profile** | One odd profile proves nothing, but mass-produced accounts leave marks. | burst · handle · avatar · follower ratio · age |

Edges are fused (`min(1, Σ wᵢ·sᵢ)`), thresholded at 0.15, clustered with seeded Louvain and
scored. A cluster of ≥ 5 accounts is flagged when its score is ≥ τ = 0.38. Ground truth is read
**only** by the evaluation code, and a test checks that relabelling it leaves detection
unchanged.

📖 **[Read the full methodology](docs/methodology.md)**: formulas, the synthetic world, how the
parameters were chosen, and complexity.

## Results

Real output of `swarmtrace run-all --seed 42` (2,150 accounts, 33,291 posts, 10.4 s wall time):

| Precision | Recall | F1 | Amplifier | Copypasta | Hashtag hijack | Hard-negative FP |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.993** | **1.000** | **0.997** | 60/60 | 40/40 | 50/50 | **0 / 325** |

**Held-out seeds** (`swarmtrace benchmark`, seeds 100–104, never used for tuning): mean F1
**0.975** (min 0.958); every campaign's recall is ≥ 0.98; at most 2 of 325 hard negatives are
flagged per seed.

**No single signal is enough.** The ablation shows each campaign is caught by a different
signal:

| Variant | F1 | Amplifier | Copypasta | Hashtag hijack |
|---|---:|---:|---:|---:|
| **all signals** | **0.997** | 1.000 | 1.000 | 1.000 |
| temporal only | 0.636 | 1.000 | 0.250 | 0.000 |
| content only | 0.421 | 0.000 | 1.000 | 0.000 |
| entities only | 0.750 | 0.000 | 1.000 | 1.000 |
| profile baseline (no graph) | 0.673 | 0.783 | 0.725 | 0.000 |

**Not a knife-edge threshold.** F1 stays within 0.01 of its best for any τ between 0.28 and
0.48, and the configured τ = 0.38 sits in the middle.

📊 **[Full evaluation](docs/evaluation.md)**: protocol, the full ablation, per-seed table,
sweep tables and caveats.

## Sample evidence card

The copypasta cluster from seed 42, written by SwarmTrace without manual editing:

> **Cluster 3: copy-paste messaging · 40 accounts · score 0.74**
>
> - **content:** median text similarity 0.78 across 6336 near-duplicate post pairs; 98% of member pairs posted near-identical text
> - **entities:** 100% of member pairs share rare hashtags or links (median 2 per pair); 40/40 members used #fixthepipesnow (only 40 accounts overall)
> - **profile:** mean profile suspicion 0.57; 22/40 accounts created between 06 Feb 2026 and 09 Feb 2026; 22/40 use the default profile image
>
> *This indicates coordination, not who operates the accounts; an analyst should review the example posts and members before taking any action.*

<details>
<summary><b>Show the full JSON card</b> (from <code>out/evidence_cards.json</code>; members and entities truncated)</summary>

```json
{
  "cluster_id": 3,
  "size": 40,
  "score": 0.7448,
  "pattern": "copy-paste messaging",
  "score_components": {
    "mean_edge_weight": 0.7827,
    "density": 0.9833,
    "temporal_fraction": 0.0156,
    "profile": 0.5657,
    "size": 0.943
  },
  "top_signals": [
    {
      "signal": "content",
      "strength": 0.9756,
      "headline": "median text similarity 0.78 across 6336 near-duplicate post pairs; 98% of member pairs posted near-identical text",
      "details": {"pair_fraction": 0.9756, "median_similarity": 0.7753, "near_duplicate_post_pairs": 6336, "jaccard_threshold": 0.7}
    },
    {
      "signal": "entities",
      "strength": 1.0,
      "headline": "100% of member pairs share rare hashtags or links (median 2 per pair); 40/40 members used #fixthepipesnow (only 40 accounts overall)",
      "details": {"pair_fraction": 1.0, "median_shared_entities": 2.0, "linked_pairs": 780}
    },
    {
      "signal": "profile",
      "strength": 0.5657,
      "headline": "mean profile suspicion 0.57; 22/40 accounts created between 06 Feb 2026 and 09 Feb 2026; 22/40 use the default profile image",
      "details": {"mean_suspicion": 0.5657, "created_in_densest_3_days": 22, "densest_window_start": "06 Feb 2026",
                  "densest_window_end": "09 Feb 2026", "default_profile_images": 22, "digit_suffix_usernames": 0,
                  "low_follower_ratio": 10, "median_account_age_days": 20.0}
    }
  ],
  "top_entities": [
    {"entity": "#fixthepipesnow", "members_using": 40, "accounts_overall": 40, "concentration": 1.0},
    {"entity": "https://kestrel-watch.example/pipeline-report", "members_using": 40, "accounts_overall": 40, "concentration": 1.0}
  ],
  "example_posts": [
    {"post_id": "p003891", "account_id": "a02077", "timestamp": "2026-03-02T16:08:39Z",
     "text": "🙂 Enough is enough, read the independent report and demand action today. Kestrel Bay people have waited almost a year for the main pipeline repair while the Water Authority keeps making excuses 📚 #FixThePipesNow #KestrelWater https://kestrel-watch.example/pipeline-report"},
    {"post_id": "p003893", "account_id": "a00377", "timestamp": "2026-03-02T16:08:49Z",
     "text": "😂 Kestrel Bay residents have waited months for the main pipeline repair while the Water Authority keeps making empty promises. Enough is ENOUGH read the leaked report and demand action TODAY. 😅 #FixThePipesNow #KestrelWater https://kestrel-watch.example/pipeline-report"},
    {"post_id": "p003895", "account_id": "a01532", "timestamp": "2026-03-02T16:09:52Z",
     "text": "Kestrel Bay people have waited months for the main pipeline repair while the Water Authority keeps making empty promises. Enough is ENOUGH, read the independent report and demand action TODAY. ☕ #FixThePipesNow #KestrelWater https://kestrel-watch.example/pipeline-report"}
  ],
  "members": ["a00133", "a00197", "a00202", "a00232", "a00287", "a00349", "... 34 more"],
  "summary": "Cluster 3 groups 40 accounts whose shared behaviour is most consistent with copy-paste messaging. Median text similarity 0.78 across 6336 near-duplicate post pairs; 98% of member pairs posted near-identical text. 100% of member pairs share rare hashtags or links (median 2 per pair); 40/40 members used #fixthepipesnow (only 40 accounts overall). Profile indicators: mean profile suspicion 0.57; 22/40 accounts created between 06 Feb 2026 and 09 Feb 2026; 22/40 use the default profile image. The coordination score is 0.74 against a flagging threshold of 0.38. This indicates coordination, not who operates the accounts; an analyst should review the example posts and members before taking any action."
}
```

</details>

## Investigate a single account

Analysts often start from a single account rather than a cluster:

```bash
swarmtrace explain a00840
```

```
╭──────────────────── a00840 · @rayan_river90 · FLAGGED ─────────────────────╮
│ Account a00840 (@rayan_river90) belongs to flagged cluster 0 (61 accounts,  │
│ synchronised amplification, score 0.81). It has 8 graph link(s) among its   │
│ top 8; the strongest is to a01262 (fused 0.82, driven by the temporal       │
│ signal). Profile suspicion 0.08: no strong profile indicators. ...          │
╰─────────────────────────────────────────────────────────────────────────────╯
```

This account is one of the amplifier campaign's *repurposed*, ordinary-looking accounts. A
profile-based detector would miss it; its reposting rhythm gives it away. Add `--json` for
machine-readable output.

## Dashboard, report and exports

| Overview | Network |
|---|---|
| ![Overview tab with KPI tiles and cluster scores against τ](docs/img/overview.png) | ![Account coordination network with flagged clusters coloured and organic accounts in grey](docs/img/network.png) |
| **Investigate** | **Evaluation** |
| ![Investigate tab: account summary, profile components and activity](docs/img/investigate.png) | ![Evaluation tab with threshold sensitivity chart and ablation table](docs/img/evaluation.png) |

- **Dashboard** (`streamlit run dashboard/app.py`): live sliders for the fusion weights, edge
  threshold and τ. Signals are cached, so a slider only re-runs fusion, Louvain and scoring. It
  has six tabs: Overview, Network, Clusters (evidence cards with download buttons), Investigate,
  Timeline (account × hour heatmap) and Evaluation (metrics, live τ sweep, ablation).
- **HTML report** (`out/report.html`): one offline file with KPIs, the interactive network,
  every evidence card and the evaluation tables. CI publishes it to
  [GitHub Pages](https://Muhammad-Hamza-dev-1899.github.io/swarmtrace/) on every push to `main`.
- **Analyst briefing** (`out/evidence_cards.md`): every card as Markdown, ready to paste into
  a ticket or wiki.
- **Graph export** (`out/graph.gexf`, `graph.graphml`): open it in Gephi or Cytoscape with
  cluster, flag, profile and per-signal edge attributes. See the
  [Gephi recipe](docs/data-format.md#opening-the-graph-in-gephi).

<details>
<summary><b>Evidence card in the dashboard</b></summary>

![Cluster evidence card with activity timeline and creation-date histogram](docs/img/cluster_card.png)

</details>

## Bring your own data

SwarmTrace runs on any export that has two CSVs:

- `accounts.csv`: `account_id, username, display_name, created_at, followers, following, bio, default_profile_image`
- `posts.csv`: `post_id, account_id, timestamp, text, hashtags, urls, repost_of`

```bash
swarmtrace validate --data my-export      # schema + sanity checks
swarmtrace analyze  --data my-export --out out/my-export
swarmtrace report   --data my-export --out out/my-export
```

See [docs/data-format.md](docs/data-format.md) for column types, the optional ground-truth
file and every output artefact. Tune thresholds with a YAML override (`-c my.yaml`), merged
over [`config/default.yaml`](config/default.yaml).

## Project structure

```
swarmtrace/
├── config/default.yaml            # every weight, threshold and generator size
├── src/swarmtrace/
│   ├── generate.py                # synthetic world + planted campaigns + hard negatives
│   ├── signals/                   # temporal · content (MinHash LSH) · entities · profile
│   ├── graph.py                   # edge fusion + seeded Louvain
│   ├── scoring.py                 # cluster scores + evidence cards
│   ├── pipeline.py                # detect() orchestration + artefact writing
│   ├── explain.py                 # per-account explanations
│   ├── evaluate.py                # P/R/F1, ablation, threshold sweeps
│   ├── benchmark.py               # held-out seed robustness
│   ├── export.py                  # Markdown briefing, GEXF / GraphML
│   ├── report.py                  # self-contained HTML report
│   ├── schema.py · io.py · config.py
│   └── cli.py                     # Typer CLI with rich output
├── dashboard/app.py               # Streamlit dashboard (6 tabs)
├── tests/                         # 43 tests: determinism, signals, hard negatives, E2E, CLI
├── scripts/                       # screenshots + demo GIF, brand assets
├── data/sample/                   # committed seed-42 sample (4.4 MB)
├── docs/                          # methodology, evaluation, data format, CLI, images
├── Dockerfile · docker-compose.yml · Makefile
└── .github/                       # CI matrix, Pages, Dependabot, issue/PR templates
```

## Limitations & ethics

- **Synthetic data.** The campaigns are planted by code written alongside the detector. Strong scores here show that the method works on these behaviours, not that it will match these numbers on real platforms, where adversaries adapt.
- **Detection ≠ attribution.** A flagged cluster shows *coordination*. It says nothing about who runs the accounts, or why. Fan clubs, newsrooms and activist groups can coordinate legitimately.
- **Analyst in the loop.** Evidence cards exist so that a human reviews the members, posts and numbers before any enforcement. SwarmTrace should never take automated action on accounts.
- **Possible false positives on organic surges.** Breaking news, live events and genuine campaigns produce bursts and shared hashtags. Popularity filters and the hard-negative tests reduce this risk but cannot remove it, and a few organic accounts do get pulled into campaign clusters on some seeds.
- **No scraping, no real people.** The project is fully offline, uses no external APIs, and every name, place and organisation is fictional.
- **Purpose.** SwarmTrace is designed for defensive information-integrity work: research, trust and safety, and election or crisis monitoring teams. It is not meant for surveilling individuals.

## Roadmap

- Validate on public labelled bot datasets (e.g. cresci-2017, TwiBot-20) through an ingestion adapter.
- Urdu and Roman-Urdu text normalisation (transliteration-aware shingling) for South Asian contexts.
- Temporal graph models (sliding-window graphs, burst-aware community tracking over time).
- Streaming ingestion with incremental MinHash LSH and windowed co-action counting.
- A multi-scale temporal signal (minutes to hours) for slower, burst-style campaigns.

## Contributing

Contributions are welcome: new signals, better explanations, evaluation rigour and docs. Please
read [CONTRIBUTING.md](CONTRIBUTING.md) first. In short, use synthetic data only, never let
detection code read labels, and never invent numbers. Run `make lint test demo` before opening
a PR, and report `swarmtrace benchmark` for any change that touches detection.

Please also read the [Code of Conduct](CODE_OF_CONDUCT.md) and the
[Security Policy](SECURITY.md). Release notes are in the [Changelog](CHANGELOG.md).

## Citation

If SwarmTrace helps your research or teaching, please cite it. GitHub shows a *Cite this
repository* button generated from [CITATION.cff](CITATION.cff).

```bibtex
@software{swarmtrace,
  title   = {SwarmTrace: explainable detection of coordinated inauthentic behaviour},
  author  = {{SwarmTrace contributors}},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/Muhammad-Hamza-dev-1899/swarmtrace}
}
```

## License

[MIT](LICENSE). All names, places and organisations in the synthetic data are fictional.
