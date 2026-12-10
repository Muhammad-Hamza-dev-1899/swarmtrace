"""Per-account profile suspicion score (not pairwise).

Intuition: one odd profile proves nothing, but operators mass-produce accounts, and that
leaves marks: many accounts born on the same day, auto-generated handles, default avatars,
following thousands while followed by nobody, and very young accounts.

Components, each in [0, 1]:

* ``creation_burst``  - z-score of the number of accounts created on the same UTC day as this
  account (relative to all days in the creation span), mapped by
  ``clip((z - 2) / (burst_z_full - 2), 0, 1)``.
* ``username_pattern`` - 1.0 for ``letters + 6 or more trailing digits``; otherwise
  ``min(1, 1.5 * digit_ratio)``.
* ``default_image``   - 1.0 if the account uses the default avatar.
* ``follower_ratio``  - ``clip(-log10((followers + 1) / (following + 1)) / 2, 0, 1)``.
* ``account_age``     - ``clip(1 - age_days / new_account_days, 0, 1)`` at the window start.

``profile`` is the weighted mean of the components (weights from config).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from swarmtrace.config import ProfileConfig
from swarmtrace.schema import Dataset

COMPONENTS: tuple[str, ...] = (
    "creation_burst",
    "username_pattern",
    "default_image",
    "follower_ratio",
    "account_age",
)
_DIGIT_TAIL = re.compile(r"^[A-Za-z_.]+\d{6,}$")


def username_score(username: str) -> float:
    """Score how auto-generated a handle looks."""
    if _DIGIT_TAIL.match(username):
        return 1.0
    digits = sum(ch.isdigit() for ch in username)
    return min(1.0, 1.5 * digits / max(1, len(username)))


def profile_scores(ds: Dataset, cfg: ProfileConfig) -> pd.DataFrame:
    """Compute the profile suspicion score and its components for every account.

    Returns:
        DataFrame with ``account_id``, one column per component, ``creation_day_count``
        and ``profile`` (weighted score in [0, 1]).
    """
    acc = ds.accounts
    if acc.empty:
        return pd.DataFrame(columns=["account_id", *COMPONENTS, "creation_day_count", "profile"])
    created = acc["created_ts"].to_numpy(dtype=np.int64)
    day = created // 86_400
    counts = pd.Series(day).value_counts()
    span = np.arange(day.min(), day.max() + 1)
    daily = counts.reindex(span, fill_value=0).to_numpy(dtype=float)
    mu, sigma = daily.mean(), max(daily.std(), 1e-9)
    day_count = counts.reindex(day).to_numpy(dtype=float)
    z = (day_count - mu) / sigma
    burst = np.clip((z - 2.0) / max(cfg.burst_z_full - 2.0, 1e-9), 0.0, 1.0)

    if "ts" in ds.posts.columns and len(ds.posts):
        window_start = int(ds.posts["ts"].min())
    else:
        window_start = int(created.max())
    age_days = (window_start - created) / 86_400.0
    age = np.clip(1.0 - age_days / cfg.new_account_days, 0.0, 1.0)

    followers = acc["followers"].to_numpy(dtype=float)
    following = acc["following"].to_numpy(dtype=float)
    ratio = np.clip(-np.log10((followers + 1.0) / (following + 1.0)) / 2.0, 0.0, 1.0)

    out = pd.DataFrame(
        {
            "account_id": acc["account_id"].to_numpy(),
            "creation_burst": burst,
            "username_pattern": [username_score(u) for u in acc["username"]],
            "default_image": acc["default_profile_image"].astype(float).to_numpy(),
            "follower_ratio": ratio,
            "account_age": age,
            "creation_day_count": day_count.astype(int),
        }
    )
    weights = {k: float(cfg.weights.get(k, 0.0)) for k in COMPONENTS}
    total = sum(weights.values()) or 1.0
    out["profile"] = sum(out[k] * w for k, w in weights.items()) / total
    return out.sort_values("account_id").reset_index(drop=True)
