"""Shared rare-entity signal (hashtags and URLs, IDF-weighted inverted index).

Intuition: everyone uses the trending hashtag, so sharing it means nothing. Two accounts that
keep sharing the same *obscure* links and tags are probably reading from the same playbook.

An inverted index maps each entity (lower-cased hashtag or URL, from original posts) to the
accounts using it. Entities used by more than ``max_account_fraction`` of accounts (popular) or
by a single account are ignored. With ``N`` accounts and document frequency ``df(e)``::

    idf(e)    = ln(N / df(e))
    S(a, b)   = sum of idf(e)^2 over rare entities shared by a and b
    M(x)      = sum of idf(e)^2 over all rare entities of x
    weight    = S(a, b) / sqrt(M(a) * M(b)) * min(1, shared(a, b) / saturation)

i.e. the IDF-weighted cosine similarity of the accounts' rare-entity sets, damped until
``saturation`` entities are shared. Cosine (rather than an overlap coefficient) stops a
low-activity account that reused one campaign link from looking as coordinated as the
campaign accounts themselves. Pairs
sharing fewer than ``min_shared`` entities are dropped. Because popular entities are removed
first, every posting list is short and the pair enumeration stays far below O(n^2).
"""

from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from swarmtrace.config import EntityConfig
from swarmtrace.schema import Dataset, split_tokens

EDGE_COLUMNS = ["a", "b", "entities", "entities_shared", "entities_idf2_sum"]


def account_entities(ds: Dataset) -> dict[str, set[str]]:
    """Map each account to the set of hashtags / URLs in its original posts."""
    originals = ds.posts[ds.posts["repost_of"] == ""]
    ents: dict[str, set[str]] = defaultdict(set)
    for acc, tags, urls in zip(
        originals["account_id"], originals["hashtags"], originals["urls"], strict=True
    ):
        for tag in split_tokens(tags):
            ents[acc].add(tag.lower())
        for url in split_tokens(urls):
            ents[acc].add(url)
    return ents


def entity_document_frequency(ds: Dataset) -> dict[str, int]:
    """Number of distinct accounts using each entity."""
    df: dict[str, int] = defaultdict(int)
    for ents in account_entities(ds).values():
        for e in ents:
            df[e] += 1
    return dict(df)


def entity_edges(ds: Dataset, cfg: EntityConfig) -> pd.DataFrame:
    """Compute shared-rare-entity edges.

    Returns:
        DataFrame with ``a``, ``b``, ``entities`` (weight in [0, 1]), ``entities_shared``
        (count of shared rare entities) and ``entities_idf2_sum``.
    """
    n_accounts = max(2, ds.n_accounts)
    ents = account_entities(ds)
    index: dict[str, list[str]] = defaultdict(list)
    for acc in sorted(ents):
        for e in ents[acc]:
            index[e].append(acc)
    max_df = cfg.max_account_fraction * n_accounts
    idf: dict[str, float] = {}
    for e, accs in index.items():
        if 2 <= len(accs) <= max_df:
            idf[e] = math.log(n_accounts / len(accs))
    mass: dict[str, float] = defaultdict(float)
    for acc, es in ents.items():
        mass[acc] = sum(idf.get(e, 0.0) ** 2 for e in es)

    shared_sum: dict[tuple[str, str], float] = defaultdict(float)
    shared_cnt: dict[tuple[str, str], int] = defaultdict(int)
    for e in sorted(idf):
        accs = sorted(index[e])
        w = idf[e] ** 2
        for i in range(len(accs)):
            for j in range(i + 1, len(accs)):
                key = (accs[i], accs[j])
                shared_sum[key] += w
                shared_cnt[key] += 1

    rows = []
    for key, cnt in shared_cnt.items():
        if cnt < cfg.min_shared:
            continue
        a, b = key
        s = shared_sum[key]
        denom = math.sqrt(mass[a] * mass[b])
        if denom <= 0:
            continue
        weight = min(1.0, s / denom) * min(1.0, cnt / cfg.saturation)
        rows.append((a, b, weight, cnt, s))
    out = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    return out.sort_values(["a", "b"]).reset_index(drop=True)
