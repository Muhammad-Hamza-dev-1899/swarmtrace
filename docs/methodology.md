# Methodology

SwarmTrace turns raw accounts and posts into **reviewable evidence of coordination**. The
pipeline has four stages:

1. **Signals.** Three pairwise coordination signals (temporal, content, entities) plus one
   per-account profile score.
2. **Fusion.** A weighted sum per account pair gives one coordination graph.
3. **Clustering.** Seeded Louvain communities on that graph.
4. **Scoring and explanation.** Each cluster gets a score and, if it passes τ, an evidence
   card built only from computed numbers.

Each design choice below favours *explainability* and *robustness to organic surges* over raw
recall.

> **Contents:** [Synthetic world](#the-synthetic-world-generatepy) ·
> [Temporal](#1-temporal-co-action-signalstemporalpy) ·
> [Content](#2-near-duplicate-content-signalscontentpy) ·
> [Entities](#3-shared-rare-entities-signalsentitiespy) ·
> [Profile](#4-profile-suspicion-signalsprofilepy-per-account) ·
> [Fusion, clustering, scoring](#fusion-clustering-and-scoring-graphpy-scoringpy) ·
> [Evidence cards](#evidence-cards) · [Account explanations](#account-explanations-explainpy) ·
> [Complexity](#complexity-and-performance)

## The synthetic world (`generate.py`)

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

All weights and thresholds live in [`config/default.yaml`](../config/default.yaml). Paths below are relative to `src/swarmtrace/`.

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

### Evidence cards

Cards (`scoring.EvidenceBuilder`) are filled from templates, never free-form text. For every
signal that links at least 5% of member pairs, the card reports the share of linked pairs, a
median, and the most telling detail:

- **Temporal:** median synchronised actions per linked pair, plus the post most members
  reposted.
- **Content:** median Jaccard similarity and the number of near-duplicate post pairs.
- **Entities:** median shared rare entities per pair, plus the entity with the highest
  member concentration, compared with how many accounts used it overall.
- **Profile:** the densest 3-day creation window, default avatars, digit-suffix handles and
  low follower ratios.

Top entities exclude popular ones (used by more than 5% of accounts) and include
`repost:<post_id>` targets, so a card can say *"48/61 members reposted p017801"*. Example posts
are the earliest posts from distinct members. For temporal clusters they are reposts of the
most-reposted post; otherwise they are originals that carry the top hashtag or URL. Every card ends with the same
caveat: detection shows coordination, not who operates the accounts.

### Account explanations (`explain.py`)

`swarmtrace explain <account_id>` and the dashboard's **Investigate** tab start from one
account instead of one cluster. They list:

- the account's cluster and whether that cluster is flagged;
- its strongest links, each split into temporal, content and entity contributions and marked
  as in or out of the thresholded graph;
- its five profile components, with the reason for any component ≥ 0.5;
- its activity window.

The summary is templated from the same numbers, for example *"the strongest is to a01262
(fused 0.82, driven by the temporal signal)"*.

### Complexity and performance

No step compares all pairs of accounts:

| Step | Candidate generation | Cost on the seed-42 world (2,150 accounts, 33k posts) |
|---|---|---|
| Temporal | per-target sorted timestamps + sliding window; popular targets dropped | well under 1 s |
| Content | MinHash LSH buckets, exact Jaccard only on candidates | about 5–6 s (the dominant cost) |
| Entities | inverted index; popular and singleton entities dropped | well under 1 s |
| Fusion + Louvain + scoring | sparse edge table | well under 1 s per configuration |

Signals are computed once per dataset and cached. The ablation, the sweeps and the dashboard
sliders then re-run only fusion, clustering and scoring. `swarmtrace run-all` takes about 10 s
end to end, including generation, evaluation, sweeps and the HTML report.
