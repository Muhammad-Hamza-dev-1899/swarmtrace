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
