"""Near-duplicate content signal (char shingles + MinHash LSH).

Intuition: people describe the same event in their own words; copy-paste operations post one
script with cosmetic edits (synonyms, punctuation, emoji, word order).

Texts are normalised (lowercase, URLs / mentions / emoji / punctuation removed), cut into
character ``shingle_size``-grams and hashed with MinHash. An LSH index (datasketch) proposes
candidate pairs at the Jaccard ``threshold``; candidates are verified with exact Jaccard, so the
LSH only prunes and never invents matches. Reposts are skipped (they are the temporal signal's
job) and so are texts shorter than ``min_chars`` after normalisation.

With ``n`` near-duplicate cross-account post pairs between accounts ``a`` and ``b`` and
``n_a``, ``n_b`` eligible posts::

    weight(a, b) = min(1, n / min(n_a, n_b)) * (1 - exp(-n / saturation))

The first factor normalises by how much the accounts post; the second requires repeated
evidence before the weight approaches 1. Pairs with ``n < min_dup_pairs`` are dropped.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH

from swarmtrace.config import ContentConfig
from swarmtrace.schema import Dataset

EDGE_COLUMNS = ["a", "b", "content", "content_dup_pairs", "content_median_sim"]

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase and strip URLs, mentions, emoji, symbols and punctuation.

    Letters and digits of any script are kept, so non-Latin text survives normalisation.
    """
    text = _URL_RE.sub(" ", text.lower())
    text = _MENTION_RE.sub(" ", text)
    kept = [ch if unicodedata.category(ch)[0] in ("L", "N") else " " for ch in text]
    return _SPACE_RE.sub(" ", "".join(kept)).strip()


def shingles(text: str, k: int) -> set[bytes]:
    """Return the set of character ``k``-grams of ``text`` (UTF-8 encoded)."""
    if len(text) < k:
        return {text.encode("utf-8")} if text else set()
    return {text[i : i + k].encode("utf-8") for i in range(len(text) - k + 1)}


def jaccard(a: set[bytes], b: set[bytes]) -> float:
    """Exact Jaccard similarity of two sets."""
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(
    texts: list[str], owners: list[str], cfg: ContentConfig
) -> list[tuple[int, int, float]]:
    """Find cross-owner near-duplicate text pairs ``(i, j, jaccard)`` with ``i < j``."""
    sets = [shingles(t, cfg.shingle_size) for t in texts]
    if len(sets) < 2:
        return []
    hashes = MinHash.bulk(sets, num_perm=cfg.num_perm, seed=1)
    lsh = MinHashLSH(threshold=cfg.threshold, num_perm=cfg.num_perm)
    for i, mh in enumerate(hashes):
        lsh.insert(i, mh, check_duplication=False)
    found: list[tuple[int, int, float]] = []
    for i, mh in enumerate(hashes):
        for j in lsh.query(mh):
            if j <= i or owners[i] == owners[j]:
                continue
            sim = jaccard(sets[i], sets[j])
            if sim >= cfg.threshold:
                found.append((i, int(j), sim))
    found.sort()
    return found


def content_edges(ds: Dataset, cfg: ContentConfig) -> pd.DataFrame:
    """Compute near-duplicate content edges.

    Returns:
        DataFrame with ``a``, ``b``, ``content`` (weight in [0, 1]), ``content_dup_pairs`` and
        ``content_median_sim`` (median Jaccard of the near-duplicate pairs).
    """
    originals = ds.posts[ds.posts["repost_of"] == ""]
    norm = [normalize_text(t) for t in originals["text"]]
    owners_all = originals["account_id"].tolist()
    keep = [i for i, t in enumerate(norm) if len(t) >= cfg.min_chars]
    texts = [norm[i] for i in keep]
    owners = [owners_all[i] for i in keep]
    eligible = pd.Series(owners).value_counts().to_dict()

    pair_sims: dict[tuple[str, str], list[float]] = defaultdict(list)
    for i, j, sim in near_duplicate_pairs(texts, owners, cfg):
        a, b = owners[i], owners[j]
        key = (a, b) if a < b else (b, a)
        pair_sims[key].append(sim)

    rows = []
    for (a, b), sims in pair_sims.items():
        n = len(sims)
        if n < cfg.min_dup_pairs:
            continue
        coverage = min(1.0, n / max(1, min(eligible[a], eligible[b])))
        weight = coverage * (1.0 - float(np.exp(-n / cfg.saturation)))
        rows.append((a, b, weight, n, float(np.median(sims))))
    out = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    return out.sort_values(["a", "b"]).reset_index(drop=True)
