"""Exports for analysts and other tools.

* :func:`briefing_markdown` - evidence cards as a Markdown briefing that can be pasted into a
  ticket, wiki page or incident report.
* :func:`export_graph` - the coordination graph as GEXF (Gephi) or GraphML (Cytoscape, yEd),
  with cluster, flag and profile attributes on nodes and per-signal weights on edges.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx

from swarmtrace import __version__
from swarmtrace.config import Config
from swarmtrace.pipeline import DetectionResult
from swarmtrace.schema import Dataset

GRAPH_FORMATS = ("gexf", "graphml")


def annotated_graph(result: DetectionResult, ds: Dataset) -> nx.Graph:
    """Copy of the thresholded graph with analyst-friendly node and edge attributes."""
    cluster_of = result.cluster_of()
    flagged = {c.cluster_id for c in result.flagged_clusters}
    usernames = ds.accounts.set_index("account_id")["username"].to_dict()
    profile = result.signals.profile.set_index("account_id")["profile"].to_dict()
    g = nx.Graph()
    for node in sorted(result.graph.nodes):
        cid = cluster_of.get(node, -1)
        g.add_node(
            node,
            label=str(usernames.get(node, node)),
            cluster=int(cid),
            flagged=bool(cid in flagged),
            profile=round(float(profile.get(node, 0.0)), 4),
        )
    for a, b, d in sorted(result.graph.edges(data=True)):
        g.add_edge(
            a,
            b,
            weight=round(float(d["weight"]), 4),
            temporal=round(float(d["temporal"]), 4),
            content=round(float(d["content"]), 4),
            entities=round(float(d["entities"]), 4),
        )
    return g


def export_graph(result: DetectionResult, ds: Dataset, path: str | Path, fmt: str) -> Path:
    """Write the coordination graph as ``gexf`` or ``graphml``."""
    if fmt not in GRAPH_FORMATS:
        raise ValueError(f"Unknown graph format {fmt!r}; choose from {GRAPH_FORMATS}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = annotated_graph(result, ds)
    if fmt == "gexf":
        nx.write_gexf(g, path)
    else:
        nx.write_graphml(g, path)
    return path


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def briefing_markdown(
    result: DetectionResult,
    ds: Dataset,
    cfg: Config,
    metrics: dict[str, Any] | None = None,
    data_dir: str | Path = "",
) -> str:
    """Render all evidence cards as one Markdown analyst briefing."""
    now = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# SwarmTrace analyst briefing",
        "",
        f"*Generated {now} by SwarmTrace {__version__} from `{data_dir}`.*",
        "",
        "> Detection indicates **coordination, not attribution**. Review the evidence and the "
        "example posts before taking any action.",
        "",
        "## Summary",
        "",
        "| Accounts | Posts | Clusters flagged | Accounts flagged | Edge threshold | τ |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {ds.n_accounts:,} | {ds.n_posts:,} | {len(result.flagged_clusters)} "
        f"| {len(result.flagged_accounts):,} | {cfg.graph.edge_threshold:.2f} "
        f"| {cfg.scoring.tau:.2f} |",
        "",
    ]
    if metrics:
        hn = metrics["hard_negatives"]
        lines += [
            "Evaluation against planted ground truth: "
            f"precision **{metrics['precision']:.3f}**, recall **{metrics['recall']:.3f}**, "
            f"F1 **{metrics['f1']:.3f}**, hard-negative false positives "
            f"**{hn['false_positives']}/{hn['accounts']}**.",
            "",
        ]
    if result.cards:
        lines += ["| Cluster | Pattern | Accounts | Score |", "|---:|---|---:|---:|"]
        lines += [
            f"| [{c.cluster_id}](#cluster-{c.cluster_id}) | {c.pattern} | {c.size} "
            f"| {c.score:.2f} |"
            for c in result.cards
        ]
        lines.append("")
    else:
        lines += ["No cluster passed the flagging threshold.", ""]

    for card in result.cards:
        lines += [
            f'<a id="cluster-{card.cluster_id}"></a>',
            "",
            f"## Cluster {card.cluster_id}: {card.pattern}",
            "",
            f"**{card.size} accounts · score {card.score:.2f}** · "
            + " · ".join(
                f"{k.replace('_', ' ')} {v:.2f}" for k, v in card.score_components.items()
            ),
            "",
            card.summary,
            "",
            "### Evidence",
            "",
        ]
        lines += [f"- **{s.signal}**: {s.headline}" for s in card.top_signals]
        lines.append("")
        if card.top_entities:
            lines += [
                "### Top shared entities",
                "",
                "| Entity | Members using | Accounts overall |",
                "|---|---:|---:|",
            ]
            lines += [
                f"| `{_md_escape(e['entity'])}` | {e['members_using']} | {e['accounts_overall']} |"
                for e in card.top_entities
            ]
            lines.append("")
        lines += ["### Example posts", ""]
        for p in card.example_posts:
            lines += [
                f"> {_md_escape(p['text'])}",
                f"> — `{p['account_id']}` · {p['timestamp']} · `{p['post_id']}`",
                "",
            ]
        lines += [
            "<details><summary>Member accounts</summary>",
            "",
            ", ".join(f"`{m}`" for m in card.members),
            "",
            "</details>",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def write_briefing(
    result: DetectionResult,
    ds: Dataset,
    cfg: Config,
    path: str | Path,
    metrics: dict[str, Any] | None = None,
    data_dir: str | Path = "",
) -> Path:
    """Write :func:`briefing_markdown` to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(briefing_markdown(result, ds, cfg, metrics, data_dir), encoding="utf-8")
    return path
