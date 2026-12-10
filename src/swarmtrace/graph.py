"""Edge fusion and community detection.

For every account pair seen by at least one pairwise signal::

    fused(a, b) = min(1, w_t * temporal + w_c * content + w_e * entities)

The weights are not forced to sum to one: a pair that is perfectly synchronised but shares no
text should still be a strong edge. Edges below ``edge_threshold`` are dropped, the rest form a
weighted undirected graph and Louvain (``networkx.community.louvain_communities``, seeded)
partitions it into clusters. Per-signal contributions are stored on every edge for evidence.
"""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx
import pandas as pd

from swarmtrace.config import GraphConfig
from swarmtrace.signals import EDGE_SIGNALS, SignalBundle

FUSED_COLUMNS = [
    "a",
    "b",
    "temporal",
    "content",
    "entities",
    "contrib_temporal",
    "contrib_content",
    "contrib_entities",
    "fused",
]


def fuse_edges(
    signals: SignalBundle, cfg: GraphConfig, active: Iterable[str] | None = None
) -> pd.DataFrame:
    """Combine pairwise signal edges into one table with fused weights.

    Args:
        signals: Signal outputs.
        cfg: Graph configuration (fusion weights).
        active: Signals to use (default: all). Inactive signals get weight 0 (ablation).

    Returns:
        DataFrame with raw signal weights, extra evidence columns, per-signal contributions
        and ``fused`` for every pair seen by at least one active signal.
    """
    active_set = set(EDGE_SIGNALS if active is None else active)
    merged: pd.DataFrame | None = None
    for name in EDGE_SIGNALS:
        table = signals.edge_table(name)
        if name not in active_set or table.empty:
            continue
        table = table.copy()
        merged = table if merged is None else merged.merge(table, on=["a", "b"], how="outer")
    if merged is None:
        return pd.DataFrame(columns=FUSED_COLUMNS)
    for name in EDGE_SIGNALS:
        if name not in merged.columns:
            merged[name] = 0.0
    merged = merged.fillna(0.0)
    fused = 0.0
    for name in EDGE_SIGNALS:
        weight = float(cfg.weights.get(name, 0.0)) if name in active_set else 0.0
        merged[f"contrib_{name}"] = weight * merged[name]
        fused = fused + merged[f"contrib_{name}"]
    merged["fused"] = pd.Series(fused, index=merged.index).clip(0.0, 1.0)
    return merged.sort_values(["a", "b"]).reset_index(drop=True)


def build_graph(edges: pd.DataFrame, threshold: float) -> nx.Graph:
    """Build an undirected weighted graph from fused edges with ``fused >= threshold``.

    Edges are inserted in sorted order so Louvain results are reproducible for a given seed.
    """
    g = nx.Graph()
    kept = edges[edges["fused"] >= threshold].sort_values(["a", "b"])
    for row in kept.itertuples(index=False):
        g.add_edge(
            row.a,
            row.b,
            weight=float(row.fused),
            temporal=float(row.temporal),
            content=float(row.content),
            entities=float(row.entities),
        )
    return g


def detect_communities(g: nx.Graph, resolution: float = 1.0, seed: int = 42) -> list[list[str]]:
    """Partition ``g`` with seeded Louvain.

    Returns:
        Communities as sorted member lists, ordered by size (desc) then first member.
    """
    if g.number_of_nodes() == 0:
        return []
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    out = [sorted(c) for c in comms]
    out.sort(key=lambda c: (-len(c), c[0]))
    return out
