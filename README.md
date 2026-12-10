# SwarmTrace

**Explainable detection of Coordinated Inauthentic Behaviour: find bot and sock-puppet networks, and show the analyst exactly why each one was flagged.**

[![CI](https://github.com/<USER>/swarmtrace/actions/workflows/ci.yml/badge.svg)](https://github.com/<USER>/swarmtrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

![SwarmTrace dashboard: account coordination network with three flagged clusters](docs/img/network.png)

SwarmTrace takes account and post data and computes four coordination signals between accounts. It fuses them into a weighted account graph, finds clusters with Louvain, scores each cluster, and writes an **evidence card** for every flagged cluster. Each card is a plain-English explanation generated from concrete numbers, so a claim like *"90% of member pairs reposted the same posts within 30 s"* can be traced to a computed value. A synthetic world generator with **planted campaigns and hard negatives** lets detection quality be measured with real precision, recall and F1.

Fully offline · deterministic (seeded) · full pipeline in about 10 s on a laptop CPU · no real people, organisations or places.

## Why this matters

Coordinated Inauthentic Behaviour is when groups of accounts, often automated or centrally operated, pose as independent voices to make a narrative look bigger or more organic than it is. It threatens information integrity because it distorts what people think others believe, and it can drown out genuine local conversation. Trust-and-safety and threat-intelligence analysts face huge volumes and must justify every decision, so a detector that only outputs a score is hard to act on. SwarmTrace focuses on **explainable, reviewable evidence** that an analyst can check quickly and challenge.

## Architecture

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
    V --> R["Static HTML report<br/>(pyvis, offline)"]
    V --> D["Streamlit dashboard"]
    G -. ground_truth.csv .-> X["Evaluation<br/>P / R / F1 · ablation"]
    K --> X
```

Ground truth is read **only** by `evaluate.py` and the dashboard's Evaluation tab. The detector strips it before running, and a test checks that relabelling the ground truth leaves detection unchanged.

## Quickstart

**Docker (one line):** builds the image, generates the seed-42 demo data on first start and serves the dashboard at <http://localhost:8501>.

```bash
docker compose up --build
```

Batch run in a container, writing artefacts to `./out`:

```bash
mkdir -p out && docker compose --profile pipeline run --rm pipeline
```

**Local install (venv or conda, Python 3.11):**

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # or: conda create -n swarmtrace python=3.11 && conda activate swarmtrace
pip install -e '.[dev]'
swarmtrace run-all --seed 42          # generate → analyze → evaluate → report
streamlit run dashboard/app.py        # dashboard on :8501
```

Individual steps:

```bash
swarmtrace generate --seed 42 --out data/demo      # also --n-organic, --n-amplifier, --days, ...
swarmtrace analyze  --data data/demo --out out/    # edges.parquet, clusters.json, evidence_cards.json
swarmtrace evaluate --data data/demo --out out/    # metrics.json, ablation.md
swarmtrace report   --data data/demo --out out/    # out/report.html (self-contained, works offline)
```

`make install | lint | test | demo | dashboard | docker` wrap the same commands. A small seed-42 world is committed in [`data/sample/`](data/sample) (1,350 accounts, 24.5k posts, 4.4 MB), so you can try it without generating anything: `swarmtrace evaluate --data data/sample`.

## The synthetic world

A 14-day window of fictional posts about neutral local topics: the Kestrel Bay water supply, a Marhaven Mavericks v Kestrel Kites cricket match, a "NovaLink" telecom outage, board exam results, monsoon rain, traffic, food and a book fair.

| Population | Size | Behaviour |
|---|---:|---|
| Organic | 2,000 | Creation dates spread over 2017–2026, heavy-tailed activity (lognormal rates), non-homogeneous Poisson posting on an Asia/Karachi diurnal curve, template + random-vocabulary text, organic reposts with lognormal delays (median 25 min) |
| **Amplifier** campaign | 60 | 80% created within a 3-day window with `name+6–8 digits` handles, default avatars and follow-spam ratios; 20% are older, ordinary-looking repurposed accounts. They repost four seed accounts' posts within 8–40 s of each other; each member's participation is Beta-distributed and 8% of reposts are sloppy (minutes late) |
| **Copypasta** campaign | 40 | One message template with synonym swaps, punctuation, emoji, casing and sentence-order changes, all linking the same URL, in six waves staggered over 15 minutes |
| **Hashtag-hijack** campaign | 50 | Eight 1–2 hour bursts pushing `#NovaLinkRefundNow` with six rotating short links per burst, varied wording, 20% filler posts. Thirty organic accounts also adopt the hashtag or a link on their own |
| Hard negative: breaking-news spike | 300 organic | The Mavericks win the final: about 300 accounts post within hours using one popular hashtag, with varied wording, plus viral reposts |
| Hard negative: power users | 25 organic | 150–400 posts each over the window |

Every campaign account also posts normal-looking noise. `ground_truth.csv` has `account_id, campaign` and an extra `cohort` column (`normal`, `breaking_news_spike`, `power_user`, `amplified_seed`, `hashtag_adopter`, `campaign`) used to count false positives among the hard negatives.

## How detection works

All weights and thresholds live in [`config/default.yaml`](config/default.yaml).

### 1. Temporal co-action (`signals/temporal.py`)
> *Independent people rarely act on the same target within the same half-minute again and again.*

Actions are reposts of a post, or originals using a hashtag or URL. Hashtags and URLs used by more than 5% of accounts are popular, so they are not evidence. Per target, a sliding window over sorted timestamps finds account pairs acting within `w = 30 s`; pairs straddling adjacent `floor(t/w)` buckets are still caught. A co-action event is a distinct `(target, bucket)`.

$$
\text{temporal}(a,b)=\min\!\left(1,\ \frac{\text{co\_actions}(a,b)}{\min(\text{actions}(a),\ \text{actions}(b))}\right),\qquad \text{kept if co\_actions}\ge 3
$$

### 2. Near-duplicate content (`signals/content.py`)
> *People describe events in their own words; operations post one script with cosmetic edits.*

Text is lowercased and stripped of URLs, mentions, emoji and punctuation (letters of any script are kept), then cut into character 5-gram shingles and indexed with MinHash LSH (datasketch, 128 permutations). LSH candidates are verified with exact Jaccard ≥ 0.7, so LSH only prunes and never invents a match. Reposts and texts under 30 characters are skipped. With `n` near-duplicate cross-account post pairs:

$$
\text{content}(a,b)=\min\!\left(1,\ \frac{n}{\min(n_a,n_b)}\right)\cdot\left(1-e^{-n/3}\right),\qquad \text{kept if } n\ge 2
$$

### 3. Shared rare entities (`signals/entities.py`)
> *Everyone uses the trending hashtag; sharing obscure links and tags again and again suggests a shared playbook.*

An inverted index maps each hashtag or URL to its accounts. Entities used by more than 5% of accounts (popular) or by only one account are dropped, so every posting list is short. With `idf(e) = ln(N / df(e))`, the weight is the IDF-weighted cosine of the two accounts' rare-entity sets, damped until 6 entities are shared:

$$
\text{entities}(a,b)=\frac{\sum_{e\in a\cap b}\text{idf}(e)^2}{\sqrt{\sum_{e\in a}\text{idf}(e)^2\ \sum_{e\in b}\text{idf}(e)^2}}\cdot\min\!\left(1,\frac{|a\cap b|}{6}\right),\qquad \text{kept if } |a\cap b|\ge 2
$$

Cosine rather than an overlap coefficient stops an organic account that reused one campaign link from looking as coordinated as the campaign itself. In development, switching from an overlap coefficient (saturation 4) to cosine with saturation 6 cut the organic hashtag adopters absorbed into the hijack cluster from 20 to 0.

### 4. Profile suspicion (`signals/profile.py`, per account)
> *One odd profile proves nothing, but mass-produced accounts leave marks.*

The score is a weighted mean of five components, each in [0, 1], all exposed for explanations:

| Component | Formula | Weight |
|---|---|---:|
| creation burst | `clip((z − 2) / 8, 0, 1)`, where z is the z-score of accounts created on the same UTC day | 0.30 |
| username pattern | 1 for `letters + ≥6 digits`, else `min(1, 1.5 · digit_ratio)` | 0.20 |
| default image | 1 if the default avatar is used | 0.15 |
| follower ratio | `clip(−log10((followers+1)/(following+1)) / 2, 0, 1)` | 0.20 |
| account age | `clip(1 − age_days / 365, 0, 1)` | 0.15 |

### Fusion, clustering and scoring (`graph.py`, `scoring.py`)

$$
\text{fused}(a,b)=\min\left(1,\ w_t\,\text{temporal}+w_c\,\text{content}+w_e\,\text{entities}\right),\quad w_t=w_c=w_e=1
$$

The weights are not forced to sum to one, because a perfectly synchronised pair that shares no text should still be a strong edge. Edges with `fused < 0.15` are dropped; Louvain (`networkx.community.louvain_communities`, seed 42) partitions the rest, and per-signal contributions are stored on every edge. Each cluster gets:

$$
\text{score}=0.25\,\overline{w}_{\text{fused}}+0.25\,\text{density}+0.10\,f_{\text{temporal}\ge0.3}+0.20\,\overline{\text{profile}}+0.20\,\min\!\left(1,\frac{\ln n}{\ln 50}\right)
$$

A cluster is **flagged when `n ≥ 5` and `score ≥ τ = 0.38`**. The *dominant signal* (largest summed contribution) names the pattern on the card: synchronised amplification, copy-paste messaging, or coordinated link and hashtag pushing.

**How the parameters were chosen.** The fusion weights, edge threshold, score weights and τ were selected by a small grid search over generator seeds 1–5 and 42, maximising the worst-case gap between campaign cluster scores and organic cluster scores (campaign ≥ 0.47 vs organic ≤ 0.28 on those seeds). τ sits in the middle of that gap. Held-out seeds are reported separately below.

## Results

Real output of `swarmtrace run-all --seed 42` (from `out/metrics.json`; wall time 10.4 s including data generation, ablation and the HTML report):

| Metric | Value |
|---|---:|
| Precision | **0.993** |
| Recall | **1.000** |
| F1 | **0.997** |
| Recall · amplifier | 1.000 (60/60) |
| Recall · copypasta | 1.000 (40/40) |
| Recall · hashtag_hijack | 1.000 (50/50) |
| Hard-negative false positives | **0 / 325 (0.0%)**: spike 0/300, power users 0/25 |
| Organic hashtag adopters flagged | 0 / 30 |
| Flagged clusters / accounts | 3 / 151 (one normal organic account was absorbed into the amplifier cluster) |

**Held-out seeds** (`python scripts/robustness.py`; these seeds were never used for tuning):

| Seed | Precision | Recall | F1 | Amplifier | Copypasta | Hashtag hijack | Hard-neg FP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.943 | 1.000 | 0.971 | 1.000 | 1.000 | 1.000 | 2/325 |
| 101 | 0.925 | 0.993 | 0.958 | 1.000 | 1.000 | 0.980 | 1/325 |
| 102 | 0.974 | 1.000 | 0.987 | 1.000 | 1.000 | 1.000 | 1/325 |
| 103 | 0.961 | 0.993 | 0.977 | 1.000 | 1.000 | 0.980 | 0/325 |
| 104 | 0.962 | 1.000 | 0.980 | 1.000 | 1.000 | 1.000 | 0/325 |

Mean held-out F1 is **0.975**. The precision loss comes from a few organic accounts that Louvain attaches to the edge of a campaign cluster.

### Ablation (seed 42, `out/ablation.md`)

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

## Sample evidence card

Real output from `out/evidence_cards.json` (seed 42). The member list and entities are truncated here for length.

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

## Dashboard and report

| Overview | Evidence card |
|---|---|
| ![Overview tab with KPI tiles and cluster scores](docs/img/overview.png) | ![Cluster evidence card with activity timeline and creation-date histogram](docs/img/cluster_card.png) |

- **Dashboard** (`dashboard/app.py`): live sliders for the three fusion weights, the edge threshold and τ. Signals are cached per dataset, so a slider change only re-runs fusion, Louvain and scoring. There are five tabs:
  - Overview: KPI tiles and cluster scores against τ.
  - Network: the pyvis graph with flagged clusters in distinct colours and organic accounts in grey.
  - Clusters: expandable evidence cards with an activity timeline and a creation-date histogram.
  - Timeline: an account × hour heatmap grouped by cluster, with a random unflagged sample for contrast.
  - Evaluation: metrics, per-campaign recall, organic cohorts, ablation and cluster purity.
- **Report** (`out/report.html`): a single offline file with KPI tiles, the interactive network (vis-network inlined; pyvis's CDN tags stripped), every evidence card and the evaluation tables.

Screenshots are regenerated with `pip install -e '.[screenshots]' && playwright install chromium && make screenshots`.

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

## Project structure

```
swarmtrace/
├── pyproject.toml · Makefile · Dockerfile · docker-compose.yml · LICENSE
├── config/default.yaml            # every weight, threshold and generator size
├── src/swarmtrace/
│   ├── config.py                  # typed dataclass config (mirrors default.yaml)
│   ├── schema.py · io.py          # CSV schema, Dataset, (de)serialisation
│   ├── generate.py                # synthetic world + planted campaigns + hard negatives
│   ├── signals/
│   │   ├── temporal.py            # sliding-window co-actions
│   │   ├── content.py             # char-shingle MinHash LSH near-duplicates
│   │   ├── entities.py            # IDF inverted index over hashtags/URLs
│   │   └── profile.py             # per-account suspicion + components
│   ├── graph.py                   # edge fusion + seeded Louvain
│   ├── scoring.py                 # cluster scores + evidence cards
│   ├── pipeline.py                # detect() orchestration + artefact writing
│   ├── evaluate.py                # P/R/F1, per-campaign recall, ablation
│   ├── report.py                  # self-contained HTML report (pyvis)
│   └── cli.py                     # Typer CLI with rich output
├── dashboard/app.py               # Streamlit dashboard
├── scripts/                       # screenshot capture, held-out seed robustness
├── tests/                         # pytest: determinism, signals, hard negatives, E2E, CLI
├── data/sample/                   # committed seed-42 sample (4.4 MB)
├── docs/img/                      # screenshots
└── .github/workflows/ci.yml       # ruff, pytest + run-all, docker build
```

## License

[MIT](LICENSE)
