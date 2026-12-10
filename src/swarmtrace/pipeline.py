"""End-to-end detection: signals -> fusion -> Louvain -> scoring -> evidence cards."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from swarmtrace.config import Config
from swarmtrace.graph import build_graph, detect_communities, fuse_edges
from swarmtrace.io import write_json
from swarmtrace.schema import Dataset
from swarmtrace.scoring import ClusterStats, EvidenceBuilder, EvidenceCard, score_clusters
from swarmtrace.signals import SignalBundle, compute_signals


@dataclass
class DetectionResult:
    """Everything produced by one detection run."""

    edges: pd.DataFrame
    graph: nx.Graph
    clusters: list[ClusterStats]
    cards: list[EvidenceCard]
    signals: SignalBundle

    @property
    def flagged_clusters(self) -> list[ClusterStats]:
        """Clusters that passed the size and score thresholds."""
        return [c for c in self.clusters if c.flagged]

    @property
    def flagged_accounts(self) -> set[str]:
        """Accounts that belong to any flagged cluster."""
        return {m for c in self.flagged_clusters for m in c.members}

    def cluster_of(self) -> dict[str, int]:
        """Map account id -> cluster id (accounts in the thresholded graph only)."""
        return {m: c.cluster_id for c in self.clusters for m in c.members}


def detect(
    ds: Dataset,
    cfg: Config,
    signals: SignalBundle | None = None,
    active: Iterable[str] | None = None,
    with_cards: bool = True,
    progress: Callable[[str], None] | None = None,
) -> DetectionResult:
    """Run detection on ``ds``. Ground truth, if present, is stripped before anything runs.

    Args:
        ds: Input dataset.
        cfg: Configuration.
        signals: Precomputed signals (reused across fusion settings); computed if ``None``.
        active: Subset of edge signals to fuse (ablation); all by default.
        with_cards: Build evidence cards for flagged clusters.
        progress: Optional callback receiving step names.
    """
    ds = ds.without_ground_truth()
    if signals is None:
        signals = compute_signals(ds, cfg.signals, progress=progress)
    if progress:
        progress("fusion")
    edges = fuse_edges(signals, cfg.graph, active=active)
    g = build_graph(edges, cfg.graph.edge_threshold)
    if progress:
        progress("louvain")
    communities = detect_communities(g, cfg.graph.resolution, cfg.graph.seed)
    if progress:
        progress("scoring")
    clusters = score_clusters(g, communities, signals.profile, cfg)
    cards: list[EvidenceCard] = []
    if with_cards:
        builder = EvidenceBuilder(ds, signals, cfg)
        cards = [builder.build(c) for c in clusters if c.flagged]
    return DetectionResult(edges=edges, graph=g, clusters=clusters, cards=cards, signals=signals)


def save_detection(result: DetectionResult, out_dir: str | Path) -> dict[str, Path]:
    """Write ``edges.parquet``, ``clusters.json``, ``evidence_cards.json`` and profiles.

    Returns:
        Mapping of artefact name to path.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "edges": out / "edges.parquet",
        "clusters": out / "clusters.json",
        "evidence_cards": out / "evidence_cards.json",
        "profiles": out / "profiles.csv",
    }
    result.edges.to_parquet(paths["edges"], index=False)
    write_json(
        {
            "n_clusters": len(result.clusters),
            "n_flagged": len(result.flagged_clusters),
            "n_flagged_accounts": len(result.flagged_accounts),
            "signal_timings_s": result.signals.timings,
            "clusters": [c.to_dict() for c in result.clusters],
        },
        paths["clusters"],
    )
    write_json([c.to_dict() for c in result.cards], paths["evidence_cards"])
    result.signals.profile.to_csv(paths["profiles"], index=False, lineterminator="\n")
    return paths
