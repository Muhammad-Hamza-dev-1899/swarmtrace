"""Data schema for SwarmTrace CSV inputs and the in-memory :class:`Dataset`."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ACCOUNT_COLUMNS: list[str] = [
    "account_id",
    "username",
    "display_name",
    "created_at",
    "followers",
    "following",
    "bio",
    "default_profile_image",
]

POST_COLUMNS: list[str] = [
    "post_id",
    "account_id",
    "timestamp",
    "text",
    "hashtags",
    "urls",
    "repost_of",
]

GROUND_TRUTH_COLUMNS: list[str] = ["account_id", "campaign", "cohort"]
"""``campaign`` is the label; ``cohort`` marks organic sub-populations used to measure false
positives (``normal``, ``breaking_news_spike``, ``power_user``, ``amplified_seed``,
``hashtag_adopter``) and is ``campaign`` for planted accounts."""

CAMPAIGNS: tuple[str, ...] = ("organic", "amplifier", "copypasta", "hashtag_hijack")
PLANTED_CAMPAIGNS: tuple[str, ...] = ("amplifier", "copypasta", "hashtag_hijack")
HARD_NEGATIVE_COHORTS: tuple[str, ...] = ("breaking_news_spike", "power_user")


class SchemaError(ValueError):
    """Raised when an input table does not match the expected schema."""


@dataclass
class Dataset:
    """Accounts and posts, plus optional ground truth (never used by the detector).

    ``posts`` carries an extra integer column ``ts`` (Unix seconds) added by :mod:`swarmtrace.io`.
    """

    accounts: pd.DataFrame
    posts: pd.DataFrame
    ground_truth: pd.DataFrame | None = None

    @property
    def n_accounts(self) -> int:
        """Number of accounts."""
        return len(self.accounts)

    @property
    def n_posts(self) -> int:
        """Number of posts (including reposts)."""
        return len(self.posts)

    def without_ground_truth(self) -> Dataset:
        """Return a copy that the detector may see (no labels)."""
        return Dataset(accounts=self.accounts, posts=self.posts, ground_truth=None)


def validate_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    """Raise :class:`SchemaError` if ``df`` lacks any of ``required``."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{name} is missing columns: {missing}")


def split_tokens(value: object) -> list[str]:
    """Split a space-separated hashtag / URL cell into tokens (empty or NaN -> [])."""
    if not isinstance(value, str) or not value:
        return []
    return value.split()


@dataclass
class Issue:
    """One finding from :func:`check_dataset`."""

    level: str  # "error" or "warning"
    message: str


def check_dataset(ds: Dataset) -> tuple[list[Issue], dict[str, object]]:
    """Sanity-check a loaded dataset beyond column presence.

    Returns:
        ``(issues, stats)`` where errors make detection results unreliable and warnings are
        worth a look (e.g. reposts pointing at posts outside the export window).
    """
    issues: list[Issue] = []
    acc, posts = ds.accounts, ds.posts
    dup_acc = int(acc["account_id"].duplicated().sum())
    if dup_acc:
        issues.append(Issue("error", f"{dup_acc} duplicate account_id values in accounts.csv"))
    dup_post = int(posts["post_id"].duplicated().sum())
    if dup_post:
        issues.append(Issue("error", f"{dup_post} duplicate post_id values in posts.csv"))
    negative = int(((acc["followers"] < 0) | (acc["following"] < 0)).sum())
    if negative:
        issues.append(Issue("error", f"{negative} accounts have negative follower counts"))
    reposts = posts[posts["repost_of"] != ""]
    known = set(posts["post_id"])
    dangling = int((~reposts["repost_of"].isin(known)).sum())
    if dangling:
        issues.append(
            Issue("warning", f"{dangling} reposts reference posts that are not in posts.csv")
        )
    ts = posts.drop_duplicates("post_id").set_index("post_id")["ts"]
    linked = reposts[reposts["repost_of"].isin(known)]
    if len(linked):
        early = int((linked["ts"].to_numpy() < ts.loc[linked["repost_of"]].to_numpy()).sum())
        if early:
            issues.append(
                Issue("warning", f"{early} reposts are timestamped before their original")
            )
    empty = int(((posts["text"] == "") & (posts["repost_of"] == "")).sum())
    if empty:
        issues.append(Issue("warning", f"{empty} original posts have empty text"))
    silent = int((~acc["account_id"].isin(set(posts["account_id"]))).sum())
    if silent:
        issues.append(Issue("warning", f"{silent} accounts have no posts in the window"))
    if ds.ground_truth is not None:
        gt = ds.ground_truth
        bad = sorted(set(gt["campaign"]) - set(CAMPAIGNS))
        if bad:
            issues.append(Issue("error", f"unknown campaign labels in ground_truth.csv: {bad}"))
        missing = int((~acc["account_id"].isin(set(gt["account_id"]))).sum())
        if missing:
            issues.append(Issue("warning", f"{missing} accounts are missing from ground_truth.csv"))
    span_days = (int(posts["ts"].max()) - int(posts["ts"].min())) / 86_400 if len(posts) else 0.0
    stats: dict[str, object] = {
        "accounts": len(acc),
        "posts": len(posts),
        "reposts": len(reposts),
        "window_days": round(span_days, 2),
        "posts_with_hashtags": int((posts["hashtags"] != "").sum()),
        "posts_with_urls": int((posts["urls"] != "").sum()),
        "labelled": ds.ground_truth is not None,
    }
    return issues, stats
