"""Self-contained static HTML report: KPI tiles, interactive pyvis graph, evidence cards.

The report embeds the vis-network library inline (pyvis ``cdn_resources="in_line"``) and strips
pyvis's optional Bootstrap CDN tags, so ``report.html`` opens offline with no external requests.
"""

from __future__ import annotations

import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
from jinja2 import Template
from pyvis.network import Network

from swarmtrace import __version__
from swarmtrace.pipeline import DetectionResult
from swarmtrace.schema import Dataset

# Categorical slots (dark-surface steps of the reference palette), in fixed order. Flagged
# clusters take slots in cluster-id order; everything else is a recessive grey.
CLUSTER_COLORS: tuple[str, ...] = (
    "#338ced",  # blue
    "#e76624",  # orange
    "#00a888",  # aqua
    "#d28e05",  # yellow
    "#e24d8b",  # magenta
    "#0aac23",  # green
    "#9887ef",  # violet
    "#eb6263",  # red
)
UNFLAGGED_COLOR = "#7a7f86"
SURFACE = "#15171c"
_EXTERNAL_TAG = re.compile(
    r"<(?:link|script)[^>]*(?:cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)[^>]*>(?:\s*</script>)?",
    re.IGNORECASE,
)


def cluster_color_map(result: DetectionResult) -> dict[int, str]:
    """Colour per flagged cluster id (fixed order; flagged clusters beyond 8 reuse grey-blue)."""
    out: dict[int, str] = {}
    for i, c in enumerate(sorted(result.flagged_clusters, key=lambda c: c.cluster_id)):
        out[c.cluster_id] = CLUSTER_COLORS[i] if i < len(CLUSTER_COLORS) else "#8ab4f8"
    return out


def display_graph(result: DetectionResult, min_cluster_size: int = 3, top_k: int = 6) -> nx.Graph:
    """Subgraph for display: clusters of at least ``min_cluster_size`` (flagged always kept),
    keeping each node's ``top_k`` strongest edges so dense clusters stay legible."""
    keep: set[str] = set()
    for c in result.clusters:
        if c.flagged or c.size >= min_cluster_size:
            keep.update(c.members)
    g = result.graph.subgraph(keep)
    chosen: set[tuple[str, str]] = set()
    for node in sorted(g.nodes):
        nbrs = sorted(g[node].items(), key=lambda kv: (-kv[1]["weight"], kv[0]))[:top_k]
        for other, _ in nbrs:
            chosen.add((node, other) if node < other else (other, node))
    out = nx.Graph()
    out.add_nodes_from(sorted(g.nodes))
    for a, b in sorted(chosen):
        out.add_edge(a, b, **g[a][b])
    return out


def network_html(
    result: DetectionResult,
    ds: Dataset,
    height: str = "680px",
    min_cluster_size: int = 3,
    top_k: int = 6,
) -> str:
    """Render the account graph with pyvis and return a standalone HTML document."""
    g = display_graph(result, min_cluster_size=min_cluster_size, top_k=top_k)
    colors = cluster_color_map(result)
    cluster_of = result.cluster_of()
    flagged_ids = set(colors)
    usernames = ds.accounts.set_index("account_id")["username"].to_dict()
    profile = result.signals.profile.set_index("account_id")["profile"].to_dict()

    net = Network(
        height=height,
        width="100%",
        bgcolor=SURFACE,
        font_color="#e8eaed",
        cdn_resources="in_line",
    )
    for node in g.nodes:
        cid = cluster_of.get(node, -1)
        flagged = cid in flagged_ids
        title = (
            f"{node} @{usernames.get(node, '?')}\n"
            f"cluster {cid}{' (FLAGGED)' if flagged else ''}\n"
            f"profile suspicion {profile.get(node, 0.0):.2f}\n"
            f"links shown {g.degree(node)}"
        )
        net.add_node(
            node,
            label=" ",
            title=title,
            color={
                "background": colors.get(cid, UNFLAGGED_COLOR),
                "border": SURFACE,
                "highlight": {"background": "#ffffff", "border": SURFACE},
            },
            size=13 if flagged else 7,
            borderWidth=2,
        )
    for a, b, d in g.edges(data=True):
        same_flagged = cluster_of.get(a) == cluster_of.get(b) and cluster_of.get(a) in flagged_ids
        net.add_edge(
            a,
            b,
            value=float(d["weight"]),
            title=(
                f"fused {d['weight']:.2f} | temporal {d['temporal']:.2f} | "
                f"content {d['content']:.2f} | entities {d['entities']:.2f}"
            ),
            color={"color": "#9aa0a6" if same_flagged else "#3c4043", "opacity": 0.55},
        )
    net.set_options(
        """
        {
          "nodes": {"shape": "dot"},
          "edges": {"smooth": false, "scaling": {"min": 0.5, "max": 3}},
          "interaction": {"hover": true, "tooltipDelay": 80, "navigationButtons": false},
          "physics": {
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {"gravitationalConstant": -38, "springLength": 60,
                                 "avoidOverlap": 0.3},
            "stabilization": {"enabled": true, "iterations": 220, "fit": true},
            "minVelocity": 1.5
          }
        }
        """
    )
    with tempfile.TemporaryDirectory() as tmp:
        doc = net.generate_html(name=str(Path(tmp) / "graph.html"), local=True, notebook=False)
    doc = _EXTERNAL_TAG.sub("", doc)
    # Stop the simulation once the layout has settled so the page stays light.
    doc = doc.replace(
        "return network;",
        'network.once("stabilizationIterationsDone", function () '
        "{ network.setOptions({physics: false}); network.fit(); });\n"
        '                  window.addEventListener("resize", function () { network.fit(); });\n'
        "                  return network;",
        1,
    )
    style = (
        f"<style>html,body{{margin:0;background:{SURFACE};overflow:hidden;}} .card{{border:0!important;}} "
        "#mynetwork{border:0!important;}"
        " div.vis-tooltip{background:#202124;color:#e8eaed;border:1px solid #3c4043;"
        "font:12px/1.4 ui-monospace,monospace;white-space:pre;border-radius:6px;padding:6px 8px;}"
        "</style>"
    )
    return doc.replace("</head>", style + "</head>", 1)


_TEMPLATE = Template(
    autoescape=True,
    source=r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SwarmTrace report</title>
<style>
  :root { color-scheme: dark; --bg:#0f1115; --surface:#15171c; --surface2:#1c1f26;
          --line:#2a2e37; --text:#e8eaed; --muted:#9aa0a6; --accent:#338ced; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  header { padding:28px 40px 12px; border-bottom:1px solid var(--line); }
  header h1 { margin:0; font-size:24px; font-weight:650; letter-spacing:-.01em; }
  header p { margin:4px 0 0; color:var(--muted); font-size:13px; }
  main { padding:24px 40px 60px; max-width:1400px; }
  h2 { font-size:18px; margin:34px 0 12px; font-weight:620; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }
  .kpi { background:var(--surface); border:1px solid var(--line); border-radius:10px;
         padding:14px 16px; }
  .kpi .label { color:var(--muted); font-size:12px; text-transform:uppercase;
                letter-spacing:.06em; }
  .kpi .value { font-size:28px; font-weight:650; margin-top:2px;
                font-variant-numeric:tabular-nums; }
  .panel { background:var(--surface); border:1px solid var(--line); border-radius:10px;
           overflow:hidden; }
  iframe { width:100%; height:700px; border:0; display:block; }
  .legend { display:flex; flex-wrap:wrap; gap:14px; padding:10px 14px; font-size:13px;
            color:var(--muted); border-top:1px solid var(--line); }
  .sw { display:inline-block; width:10px; height:10px; border-radius:50%;
        margin-right:6px; vertical-align:middle; }
  .card { background:var(--surface); border:1px solid var(--line); border-radius:10px;
          padding:18px 20px; margin-bottom:16px; border-left:4px solid var(--c); }
  .card h3 { margin:0 0 4px; font-size:17px; }
  .meta { color:var(--muted); font-size:13px; }
  .summary { margin:10px 0 12px; }
  ul.ev { margin:0 0 10px; padding-left:18px; }
  ul.ev li { margin:3px 0; }
  .tag { display:inline-block; font-size:11px; padding:1px 7px; border-radius:99px;
         background:var(--surface2); border:1px solid var(--line); color:var(--muted);
         margin-right:6px; text-transform:uppercase; letter-spacing:.05em; }
  table { border-collapse:collapse; width:100%; font-size:13px;
          font-variant-numeric:tabular-nums; }
  th, td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); }
  th { color:var(--muted); font-weight:560; }
  td.num, th.num { text-align:right; }
  .post { background:var(--surface2); border-radius:8px; padding:8px 10px; margin:6px 0;
          font-size:13px; }
  .post .meta { font-size:12px; }
  details summary { cursor:pointer; color:var(--muted); font-size:13px; margin-top:8px; }
  code { font-family:ui-monospace,monospace; font-size:12px; color:#c4c7c5; }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
  @media (max-width: 900px) { .grid2 { grid-template-columns:1fr; }
    main, header { padding-left:16px; padding-right:16px; } }
  footer { color:var(--muted); font-size:12px; padding:20px 40px; border-top:1px solid var(--line); }
</style>
</head>
<body>
<header>
  <h1>SwarmTrace — Coordinated Inauthentic Behaviour Detection</h1>
  <p>Data: <code>{{ data_dir }}</code> · generated {{ generated }} · SwarmTrace {{ version }}
     · synthetic data, fictional accounts</p>
</header>
<main>
  <section class="kpis">
    {% for k in kpis %}<div class="kpi"><div class="label">{{ k.label }}</div>
      <div class="value">{{ k.value }}</div></div>{% endfor %}
  </section>

  <h2>Account coordination network</h2>
  <div class="panel">
    <iframe title="Account coordination network" srcdoc="{{ graph_srcdoc }}"></iframe>
    <div class="legend">
      {% for c in legend %}<span><span class="sw" style="background:{{ c.color }}"></span>
        Cluster {{ c.id }} · {{ c.size }} accounts · {{ c.pattern }}</span>{% endfor %}
      <span><span class="sw" style="background:{{ grey }}"></span>Not flagged</span>
      <span>Showing clusters of 3+ accounts, strongest {{ top_k }} links per account.
        Hover for details, scroll to zoom.</span>
    </div>
  </div>

  <h2>Evidence cards ({{ cards|length }} flagged clusters)</h2>
  {% for card in cards %}
  <article class="card" style="--c: {{ card.color }}">
    <h3>Cluster {{ card.cluster_id }} — {{ card.pattern }}</h3>
    <div class="meta">{{ card.size }} accounts · score {{ "%.2f"|format(card.score) }}
      (τ = {{ "%.2f"|format(tau) }}) ·
      {% for k, v in card.score_components.items() %}{{ k.replace('_',' ') }} {{ "%.2f"|format(v) }}{% if not loop.last %} · {% endif %}{% endfor %}</div>
    <p class="summary">{{ card.summary }}</p>
    <ul class="ev">{% for s in card.top_signals %}
      <li><span class="tag">{{ s.signal }}</span>{{ s.headline }}</li>{% endfor %}</ul>
    <div class="grid2">
      <div>
        <div class="meta">Top shared entities</div>
        <table><tr><th>Entity</th><th class="num">Members</th><th class="num">Overall</th></tr>
        {% for e in card.top_entities %}<tr><td><code>{{ e.entity }}</code></td>
          <td class="num">{{ e.members_using }}</td><td class="num">{{ e.accounts_overall }}</td></tr>
        {% else %}<tr><td colspan="3" class="meta">No shared entities</td></tr>{% endfor %}
        </table>
      </div>
      <div>
        <div class="meta">Example posts</div>
        {% for p in card.example_posts %}<div class="post">{{ p.text }}
          <div class="meta">{{ p.account_id }} · {{ p.timestamp }} · {{ p.post_id }}</div></div>
        {% endfor %}
      </div>
    </div>
    <details><summary>{{ card.members|length }} member accounts</summary>
      <p><code>{{ card.members|join(", ") }}</code></p></details>
  </article>
  {% else %}<p class="meta">No cluster passed the flagging threshold.</p>{% endfor %}

  {% if metrics %}
  <h2>Evaluation against planted ground truth</h2>
  <div class="grid2">
    <div class="panel" style="padding:6px 8px">
      <table>
        <tr><th>Campaign</th><th class="num">Accounts</th><th class="num">Detected</th>
            <th class="num">Recall</th></tr>
        {% for name, r in metrics.per_campaign_recall.items() %}
        <tr><td>{{ name }}</td><td class="num">{{ r.accounts }}</td>
            <td class="num">{{ r.detected }}</td><td class="num">{{ "%.3f"|format(r.recall) }}</td></tr>
        {% endfor %}
      </table>
    </div>
    <div class="panel" style="padding:6px 8px">
      <table>
        <tr><th>Hard-negative cohort</th><th class="num">Accounts</th>
            <th class="num">Flagged</th><th class="num">Rate</th></tr>
        {% for name, r in metrics.hard_negatives.by_cohort.items() %}
        <tr><td>{{ name.replace('_',' ') }}</td><td class="num">{{ r.accounts }}</td>
            <td class="num">{{ r.flagged }}</td><td class="num">{{ "%.3f"|format(r.rate) }}</td></tr>
        {% endfor %}
      </table>
    </div>
  </div>
  {% if metrics.ablation %}
  <h2>Ablation</h2>
  <div class="panel" style="padding:6px 8px; overflow-x:auto">
    <table>
      <tr><th>Variant</th><th class="num">Precision</th><th class="num">Recall</th>
          <th class="num">F1</th><th class="num">Amplifier</th><th class="num">Copypasta</th>
          <th class="num">Hashtag hijack</th><th class="num">Hard-neg FP</th></tr>
      {% for r in metrics.ablation %}
      <tr><td>{{ r.variant }}</td><td class="num">{{ "%.3f"|format(r.precision) }}</td>
          <td class="num">{{ "%.3f"|format(r.recall) }}</td><td class="num">{{ "%.3f"|format(r.f1) }}</td>
          <td class="num">{{ "%.3f"|format(r.recall_amplifier) }}</td>
          <td class="num">{{ "%.3f"|format(r.recall_copypasta) }}</td>
          <td class="num">{{ "%.3f"|format(r.recall_hashtag_hijack) }}</td>
          <td class="num">{{ r.hard_negative_fp }}</td></tr>
      {% endfor %}
    </table>
  </div>
  {% endif %}
  {% endif %}
</main>
<footer>Detection indicates coordination, not attribution. Every flag needs analyst review.
  All accounts, places and organisations in this dataset are fictional.</footer>
</body>
</html>
""",
)


def render_report(
    ds: Dataset,
    result: DetectionResult,
    out_path: str | Path,
    metrics: dict[str, Any] | None = None,
    data_dir: str | Path = "",
    tau: float | None = None,
) -> Path:
    """Write the self-contained HTML report and return its path."""
    colors = cluster_color_map(result)
    cards = []
    for card in result.cards:
        d = card.to_dict()
        d["color"] = colors.get(card.cluster_id, UNFLAGGED_COLOR)
        cards.append(d)
    legend = [
        {"id": c["cluster_id"], "size": c["size"], "pattern": c["pattern"], "color": c["color"]}
        for c in cards
    ]
    kpis = [
        {"label": "Accounts", "value": f"{ds.n_accounts:,}"},
        {"label": "Posts", "value": f"{ds.n_posts:,}"},
        {"label": "Clusters flagged", "value": str(len(result.flagged_clusters))},
        {"label": "Accounts flagged", "value": f"{len(result.flagged_accounts):,}"},
    ]
    if metrics:
        kpis += [
            {"label": "F1", "value": f"{metrics['f1']:.3f}"},
            {"label": "Precision", "value": f"{metrics['precision']:.3f}"},
            {"label": "Recall", "value": f"{metrics['recall']:.3f}"},
            {
                "label": "Hard-neg FP",
                "value": f"{metrics['hard_negatives']['false_positives']}"
                f"/{metrics['hard_negatives']['accounts']}",
            },
        ]
    top_k = 6
    graph_doc = network_html(result, ds, top_k=top_k)
    page = _TEMPLATE.render(
        data_dir=str(data_dir),
        generated=datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC"),
        version=__version__,
        kpis=kpis,
        graph_srcdoc=graph_doc,  # autoescape encodes it once for the srcdoc attribute
        legend=legend,
        grey=UNFLAGGED_COLOR,
        top_k=top_k,
        cards=cards,
        tau=tau if tau is not None else 0.0,
        metrics=metrics,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
