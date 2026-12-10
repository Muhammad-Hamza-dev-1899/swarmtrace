"""Per-account explanations: why is *this* account (not) part of a flagged cluster?

Cluster evidence cards answer "why was this group flagged?". During an investigation an analyst
usually starts from a single account instead, so :func:`explain_account` gathers everything
the detector knows about one account: its cluster, its strongest links with per-signal
contributions, its profile components and its activity, plus a templated summary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from swarmtrace.config import Config
from swarmtrace.pipeline import DetectionResult
from swarmtrace.schema import Dataset
from swarmtrace.scoring import PATTERNS
from swarmtrace.signals.profile import COMPONENTS

COMPONENT_LABELS = {
    "creation_burst": "created on a day with a burst of new accounts",
    "username_pattern": "auto-generated looking username",
    "default_image": "default profile image",
    "follower_ratio": "follows far more accounts than follow it",
    "account_age": "very young account",
}


@dataclass
class Link:
    """One fused edge between the explained account and a partner."""

    partner: str
    partner_username: str
    partner_cluster: int | None
    fused: float
    temporal: float
    content: float
    entities: float
    in_graph: bool


@dataclass
class AccountExplanation:
    """Everything the detector knows about one account."""

    account_id: str
    username: str
    created_at: str
    followers: int
    following: int
    cluster_id: int | None
    cluster_size: int
    cluster_score: float | None
    cluster_flagged: bool
    pattern: str | None
    profile_score: float
    profile_components: dict[str, float]
    posts: int
    reposts: int
    first_seen: str | None
    last_seen: str | None
    n_links: int
    links: list[Link] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return asdict(self)


def _iso(ts: int | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def explain_account(
    account_id: str,
    ds: Dataset,
    result: DetectionResult,
    cfg: Config,
    top_k: int = 8,
) -> AccountExplanation:
    """Explain the detector's view of ``account_id``.

    Args:
        account_id: Account to explain.
        ds: The dataset detection ran on.
        result: Detection output for ``ds``.
        cfg: Configuration used for detection.
        top_k: Number of strongest links to report.

    Raises:
        KeyError: If the account does not exist.
    """
    accounts = ds.accounts.set_index("account_id")
    if account_id not in accounts.index:
        raise KeyError(f"Unknown account id: {account_id}")
    acc = accounts.loc[account_id]
    usernames = accounts["username"].to_dict()
    cluster_of = result.cluster_of()
    clusters = {c.cluster_id: c for c in result.clusters}

    prof_row = result.signals.profile.set_index("account_id").loc[account_id]
    components = {k: round(float(prof_row[k]), 4) for k in COMPONENTS}

    edges = result.edges
    mine = edges[(edges["a"] == account_id) | (edges["b"] == account_id)].copy()
    mine["partner"] = mine["b"].where(mine["a"] == account_id, mine["a"])
    mine = mine.sort_values(["fused", "partner"], ascending=[False, True])
    threshold = cfg.graph.edge_threshold
    links = [
        Link(
            partner=str(r.partner),
            partner_username=str(usernames.get(r.partner, "?")),
            partner_cluster=cluster_of.get(r.partner),
            fused=round(float(r.fused), 4),
            temporal=round(float(r.temporal), 4),
            content=round(float(r.content), 4),
            entities=round(float(r.entities), 4),
            in_graph=bool(r.fused >= threshold),
        )
        for r in mine.head(top_k).itertuples(index=False)
    ]

    posts = ds.posts[ds.posts["account_id"] == account_id]
    n_reposts = int((posts["repost_of"] != "").sum())
    cid = cluster_of.get(account_id)
    stats = clusters.get(cid) if cid is not None else None
    explanation = AccountExplanation(
        account_id=account_id,
        username=str(acc["username"]),
        created_at=str(acc["created_at"]),
        followers=int(acc["followers"]),
        following=int(acc["following"]),
        cluster_id=cid,
        cluster_size=stats.size if stats else 0,
        cluster_score=stats.score if stats else None,
        cluster_flagged=bool(stats.flagged) if stats else False,
        pattern=PATTERNS[stats.dominant_signal] if stats else None,
        profile_score=round(float(prof_row["profile"]), 4),
        profile_components=components,
        posts=len(posts) - n_reposts,
        reposts=n_reposts,
        first_seen=_iso(int(posts["ts"].min())) if len(posts) else None,
        last_seen=_iso(int(posts["ts"].max())) if len(posts) else None,
        n_links=len(mine),
        links=links,
    )
    explanation.summary = _summary(explanation, cfg)
    return explanation


def _summary(e: AccountExplanation, cfg: Config) -> str:
    """Templated plain-English summary built only from computed values."""
    who = f"Account {e.account_id} (@{e.username})"
    if e.cluster_id is None:
        head = (
            f"{who} has no link strong enough to enter the coordination graph "
            f"(fused weight >= {cfg.graph.edge_threshold:.2f}); it is not part of any cluster."
        )
    elif e.cluster_flagged:
        head = (
            f"{who} belongs to flagged cluster {e.cluster_id} ({e.cluster_size} accounts, "
            f"{e.pattern}, score {e.cluster_score:.2f})."
        )
    else:
        head = (
            f"{who} belongs to cluster {e.cluster_id} ({e.cluster_size} accounts), which was not "
            f"flagged (score {e.cluster_score:.2f} < τ {cfg.scoring.tau:.2f} or too small)."
        )
    parts = [head]
    strong = [link for link in e.links if link.in_graph]
    if strong:
        top = strong[0]
        signal = max(("temporal", "content", "entities"), key=lambda s: getattr(top, s))
        parts.append(
            f"It has {len(strong)} graph link(s) among its top {len(e.links)}; the strongest is to "
            f"{top.partner} (fused {top.fused:.2f}, driven by the {signal} signal)."
        )
    elif e.n_links:
        parts.append(f"It has {e.n_links} weak signal link(s), all below the edge threshold.")
    flags = [COMPONENT_LABELS[k] for k, v in e.profile_components.items() if v >= 0.5]
    if flags:
        parts.append(f"Profile suspicion {e.profile_score:.2f}: " + ", ".join(flags) + ".")
    else:
        parts.append(f"Profile suspicion {e.profile_score:.2f}: no strong profile indicators.")
    parts.append(
        f"Activity: {e.posts} posts and {e.reposts} reposts between "
        f"{e.first_seen or 'n/a'} and {e.last_seen or 'n/a'}."
    )
    return " ".join(parts)


def links_frame(e: AccountExplanation) -> pd.DataFrame:
    """Links as a DataFrame (for tables in the CLI and dashboard)."""
    return pd.DataFrame([asdict(link) for link in e.links])
