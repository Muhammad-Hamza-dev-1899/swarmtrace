"""Coordination signals.

Pairwise signals (:mod:`temporal`, :mod:`content`, :mod:`entities`) return an edge table with
columns ``a``, ``b`` (``a < b``), the signal weight in ``[0, 1]`` and signal-specific evidence
columns. :mod:`profile` returns a per-account suspicion score with its components.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from swarmtrace.config import SignalsConfig
from swarmtrace.schema import Dataset
from swarmtrace.signals.content import content_edges
from swarmtrace.signals.entities import entity_edges
from swarmtrace.signals.profile import profile_scores
from swarmtrace.signals.temporal import temporal_edges

EDGE_SIGNALS: tuple[str, ...] = ("temporal", "content", "entities")


@dataclass
class SignalBundle:
    """Output of all signals for one dataset (computed once, reused across fusion settings)."""

    temporal: pd.DataFrame
    content: pd.DataFrame
    entities: pd.DataFrame
    profile: pd.DataFrame
    timings: dict[str, float] = field(default_factory=dict)

    def edge_table(self, name: str) -> pd.DataFrame:
        """Return the edge table for signal ``name``."""
        return {"temporal": self.temporal, "content": self.content, "entities": self.entities}[name]


def compute_signals(
    ds: Dataset,
    cfg: SignalsConfig,
    progress: Callable[[str], None] | None = None,
) -> SignalBundle:
    """Run every signal on ``ds`` (ground truth is never read).

    Args:
        ds: Dataset with accounts and posts.
        cfg: Signal configuration.
        progress: Optional callback invoked with the signal name before it runs.
    """
    ds = ds.without_ground_truth()
    timings: dict[str, float] = {}
    out: dict[str, pd.DataFrame] = {}
    steps: list[tuple[str, Callable[[], pd.DataFrame]]] = [
        ("temporal", lambda: temporal_edges(ds, cfg.temporal)),
        ("content", lambda: content_edges(ds, cfg.content)),
        ("entities", lambda: entity_edges(ds, cfg.entities)),
        ("profile", lambda: profile_scores(ds, cfg.profile)),
    ]
    for name, fn in steps:
        if progress is not None:
            progress(name)
        t0 = time.perf_counter()
        out[name] = fn()
        timings[name] = round(time.perf_counter() - t0, 3)
    return SignalBundle(timings=timings, **out)


__all__ = [
    "EDGE_SIGNALS",
    "SignalBundle",
    "compute_signals",
    "content_edges",
    "entity_edges",
    "profile_scores",
    "temporal_edges",
]
