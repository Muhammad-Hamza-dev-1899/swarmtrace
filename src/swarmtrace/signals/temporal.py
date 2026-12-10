"""Temporal co-action signal.

Intuition: independent people rarely act on the *same target* within the same half-minute,
again and again. Bots and operators driven by one schedule do.

An *action* is a repost of a post (target ``rp:<post_id>``) or an original post using a hashtag
(``ht:<tag>``) or URL (``url:<url>``). Hashtags/URLs used by more than
``max_target_account_fraction`` of all accounts are popular, hence not evidence, and ignored.

For each target, actions are sorted by time and a sliding window of ``window_seconds`` finds
every pair of accounts acting within the window. Windows are anchored on time buckets
``floor(t / w)`` and pairs that straddle adjacent buckets are still caught because the window
slides over raw timestamps. A co-action *event* is a distinct ``(target, bucket)``; for accounts
``a`` and ``b``::

    weight(a, b) = min(1, co_actions(a, b) / min(actions(a), actions(b)))

where ``actions(x)`` is the number of distinct ``(target, bucket)`` events of ``x``. Pairs with
fewer than ``min_co_actions`` events are dropped. Windows crowded by more than
``max_window_accounts`` accounts are skipped (organic virality, and it bounds the pair count).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from swarmtrace.config import TemporalConfig
from swarmtrace.schema import Dataset, split_tokens

EDGE_COLUMNS = ["a", "b", "temporal", "temporal_co_actions", "temporal_median_dt"]


def build_actions(ds: Dataset, cfg: TemporalConfig) -> pd.DataFrame:
    """Return the action table ``[account_id, target, ts]`` used by the temporal signal."""
    posts = ds.posts
    n_accounts = max(1, ds.n_accounts)
    reposts = posts[posts["repost_of"] != ""]
    frames = [
        pd.DataFrame(
            {
                "account_id": reposts["account_id"].to_numpy(),
                "target": ("rp:" + reposts["repost_of"]).to_numpy(),
                "ts": reposts["ts"].to_numpy(),
            }
        )
    ]
    originals = posts[posts["repost_of"] == ""]
    rows_acc: list[str] = []
    rows_tgt: list[str] = []
    rows_ts: list[int] = []
    for acc, tags, urls, ts in zip(
        originals["account_id"],
        originals["hashtags"],
        originals["urls"],
        originals["ts"],
        strict=True,
    ):
        for tag in split_tokens(tags):
            rows_acc.append(acc)
            rows_tgt.append("ht:" + tag.lower())
            rows_ts.append(int(ts))
        for url in split_tokens(urls):
            rows_acc.append(acc)
            rows_tgt.append("url:" + url)
            rows_ts.append(int(ts))
    entity_actions = pd.DataFrame({"account_id": rows_acc, "target": rows_tgt, "ts": rows_ts})
    if not entity_actions.empty:
        reach = entity_actions.groupby("target")["account_id"].nunique()
        popular = set(reach[reach > cfg.max_target_account_fraction * n_accounts].index)
        entity_actions = entity_actions[~entity_actions["target"].isin(popular)]
    frames.append(entity_actions)
    actions = pd.concat(frames, ignore_index=True)
    actions["ts"] = actions["ts"].astype("int64")
    return actions.sort_values(["target", "ts", "account_id"], kind="stable").reset_index(drop=True)


def temporal_edges(ds: Dataset, cfg: TemporalConfig) -> pd.DataFrame:
    """Compute temporal co-action edges.

    Returns:
        DataFrame with columns ``a``, ``b``, ``temporal`` (weight in [0, 1]),
        ``temporal_co_actions`` (event count) and ``temporal_median_dt`` (seconds).
    """
    actions = build_actions(ds, cfg)
    if actions.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    w = float(cfg.window_seconds)
    acc_codes, acc_names = pd.factorize(actions["account_id"], sort=True)
    tgt_codes, _ = pd.factorize(actions["target"], sort=True)
    ts = actions["ts"].to_numpy()
    buckets = (ts // w).astype(np.int64)

    # actions(x): distinct (target, bucket) events per account.
    events = pd.DataFrame({"acc": acc_codes, "tgt": tgt_codes, "bucket": buckets})
    n_events = events.drop_duplicates().groupby("acc").size()
    actions_per_acc = np.zeros(len(acc_names), dtype=np.int64)
    actions_per_acc[n_events.index.to_numpy()] = n_events.to_numpy()

    pair_events: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    pair_dts: dict[tuple[int, int], list[float]] = defaultdict(list)
    n = len(ts)
    # Group boundaries per target (actions are sorted by target, then time).
    boundaries = np.flatnonzero(np.diff(tgt_codes)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n]])
    for s, e in zip(starts, ends, strict=True):
        if e - s < 2:
            continue
        g_ts = ts[s:e]
        g_acc = acc_codes[s:e]
        tgt = int(tgt_codes[s])
        right = 0
        for i in range(e - s):
            if right < i + 1:
                right = i + 1
            while right < e - s and g_ts[right] - g_ts[i] <= w:
                right += 1
            if right - i - 1 <= 0:
                continue
            window_accs = g_acc[i + 1 : right]
            if len(np.unique(window_accs)) > cfg.max_window_accounts:
                continue
            a_i = int(g_acc[i])
            bucket = int(g_ts[i] // w)
            for j in range(i + 1, right):
                b_j = int(g_acc[j])
                if b_j == a_i:
                    continue
                key = (a_i, b_j) if a_i < b_j else (b_j, a_i)
                ev = (tgt, bucket)
                if ev not in pair_events[key]:
                    pair_events[key].add(ev)
                    pair_dts[key].append(float(g_ts[j] - g_ts[i]))

    rows = []
    for (a, b), evs in pair_events.items():
        co = len(evs)
        if co < cfg.min_co_actions:
            continue
        denom = max(1, min(actions_per_acc[a], actions_per_acc[b]))
        rows.append(
            (
                str(acc_names[a]),
                str(acc_names[b]),
                min(1.0, co / denom),
                co,
                float(np.median(pair_dts[(a, b)])),
            )
        )
    out = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    return out.sort_values(["a", "b"]).reset_index(drop=True)
