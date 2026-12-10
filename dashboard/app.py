"""SwarmTrace Streamlit dashboard.

Run with ``streamlit run dashboard/app.py`` (or ``make dashboard``). If ``data/demo`` is missing
it is generated with seed 42 on first load. Signals are computed once per dataset and cached;
moving a slider only re-runs fusion, Louvain and scoring.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from swarmtrace.config import Config, load_config, with_overrides
from swarmtrace.evaluate import evaluate
from swarmtrace.generate import generate_to_dir
from swarmtrace.io import read_dataset
from swarmtrace.pipeline import DetectionResult, detect
from swarmtrace.report import UNFLAGGED_COLOR, cluster_color_map, network_html
from swarmtrace.schema import Dataset
from swarmtrace.signals import SignalBundle, compute_signals

TITLE = "SwarmTrace — Coordinated Inauthentic Behaviour Detection"
DEFAULT_DATA = Path(os.environ.get("SWARMTRACE_DATA", "data/demo"))
DATA_ROOT = Path(os.environ.get("SWARMTRACE_DATA_ROOT", "data"))
CHART_BG = "rgba(0,0,0,0)"
GRID = "#2a2e37"
INK = "#e8eaed"
MUTED = "#9aa0a6"
SEQ_BLUE = ["#15171c", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"]

st.set_page_config(page_title="SwarmTrace", page_icon="🕸️", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1500px;}
      h1 {font-size: 1.7rem !important; font-weight: 650 !important; letter-spacing: -.01em;}
      div[data-testid="stMetric"] {background: #1a1d23; border: 1px solid #2a2e37;
          border-radius: 10px; padding: 12px 16px;}
      div[data-testid="stMetricLabel"] p {color: #9aa0a6; text-transform: uppercase;
          font-size: .72rem; letter-spacing: .06em;}
      .ev-tag {display:inline-block; font-size:.7rem; padding:1px 8px; border-radius:99px;
          border:1px solid #2a2e37; color:#9aa0a6; text-transform:uppercase;
          letter-spacing:.05em; margin-right:6px;}
      .post {background:#1a1d23; border-radius:8px; padding:8px 10px; margin:6px 0;
          font-size:.88rem;}
      .post small {color:#9aa0a6;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- data & caching
def ensure_demo_data(path: Path) -> None:
    """Generate the default seed-42 dataset if ``path`` has no data yet."""
    if not (path / "accounts.csv").exists():
        with st.spinner(f"First run: generating demo data (seed 42) in {path} ..."):
            cfg = load_config()
            cfg.generator.seed = 42
            generate_to_dir(cfg.generator, path)


def data_dirs() -> list[Path]:
    """Sub-directories of the data root that contain a dataset."""
    found: list[Path] = []
    if DATA_ROOT.exists():
        found = sorted({p.parent for p in DATA_ROOT.glob("*/accounts.csv")})
    if DEFAULT_DATA not in found:
        found.insert(0, DEFAULT_DATA)
    return found


@st.cache_resource(show_spinner="Loading dataset ...")
def load_data(path: str, mtime: float) -> Dataset:
    """Load a dataset (cache keyed on path and modification time)."""
    del mtime
    return read_dataset(path)


@st.cache_resource(show_spinner="Computing coordination signals (once per dataset) ...")
def load_signals(path: str, mtime: float) -> SignalBundle:
    """Compute signals once per dataset."""
    ds = load_data(path, mtime)
    return compute_signals(ds, load_config().signals)


def make_config(w_t: float, w_c: float, w_e: float, threshold: float, tau: float) -> Config:
    """Default config with the sidebar overrides applied."""
    return with_overrides(
        load_config(),
        graph={
            "weights": {"temporal": w_t, "content": w_c, "entities": w_e},
            "edge_threshold": threshold,
        },
        scoring={"tau": tau},
    )


@st.cache_resource(show_spinner="Re-running detection ...", max_entries=32)
def run_detection(path: str, mtime: float, params: tuple[float, ...]) -> DetectionResult:
    """Fusion + Louvain + scoring + evidence cards for one slider setting."""
    ds = load_data(path, mtime)
    return detect(ds, make_config(*params), signals=load_signals(path, mtime))


@st.cache_data(show_spinner="Evaluating and running ablation ...", max_entries=16)
def run_evaluation(path: str, mtime: float, params: tuple[float, ...]) -> dict[str, Any]:
    """Metrics and ablation for one slider setting (needs ground truth)."""
    ds = load_data(path, mtime)
    result = run_detection(path, mtime, params)
    return evaluate(ds, make_config(*params), result=result, with_ablation=True)


def style_fig(fig: go.Figure, height: int = 320) -> go.Figure:
    """Dark, recessive chart styling shared by every figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font={"color": INK, "size": 13},
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        hoverlabel={"bgcolor": "#202124", "font_color": INK},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("SwarmTrace")
st.sidebar.caption("Explainable CIB detection on synthetic, fictional data.")
ensure_demo_data(DEFAULT_DATA)
dirs = data_dirs()
data_choice = st.sidebar.selectbox("Data directory", [str(d) for d in dirs], index=0)
data_path = Path(data_choice)
if not (data_path / "accounts.csv").exists():
    st.error(f"No dataset found in {data_path}.")
    st.stop()
mtime = (data_path / "posts.csv").stat().st_mtime

defaults = load_config()
st.sidebar.subheader("Edge fusion weights")
w_t = st.sidebar.slider("Temporal", 0.0, 2.0, float(defaults.graph.weights["temporal"]), 0.05)
w_c = st.sidebar.slider("Content", 0.0, 2.0, float(defaults.graph.weights["content"]), 0.05)
w_e = st.sidebar.slider("Entities", 0.0, 2.0, float(defaults.graph.weights["entities"]), 0.05)
st.sidebar.subheader("Thresholds")
threshold = st.sidebar.slider(
    "Edge threshold", 0.05, 0.8, float(defaults.graph.edge_threshold), 0.01
)
tau = st.sidebar.slider("Cluster score τ", 0.1, 0.95, float(defaults.scoring.tau), 0.01)
params = (w_t, w_c, w_e, threshold, tau)
if st.sidebar.button("Reset to defaults"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

ds = load_data(str(data_path), mtime)
result = run_detection(str(data_path), mtime, params)
has_truth = ds.ground_truth is not None
metrics = run_evaluation(str(data_path), mtime, params) if has_truth else None
colors = cluster_color_map(result)
st.sidebar.caption(
    f"{ds.n_accounts:,} accounts · {ds.n_posts:,} posts · "
    f"signals computed in {sum(result.signals.timings.values()):.1f}s"
)

# --------------------------------------------------------------------------- header
st.title(TITLE)
st.caption(
    "Coordination signals → fused account graph → Louvain clusters → scored, explained "
    "evidence cards. All accounts, places and organisations are fictional."
)
tabs = st.tabs(["Overview", "Network", "Clusters", "Timeline", "Evaluation"])

# --------------------------------------------------------------------------- overview
with tabs[0]:
    cols = st.columns(5)
    cols[0].metric("Accounts", f"{ds.n_accounts:,}")
    cols[1].metric("Posts", f"{ds.n_posts:,}")
    cols[2].metric("Clusters flagged", len(result.flagged_clusters))
    cols[3].metric("Accounts flagged", f"{len(result.flagged_accounts):,}")
    cols[4].metric("F1", f"{metrics['f1']:.3f}" if metrics else "n/a")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Flagged clusters")
        if result.cards:
            table = pd.DataFrame(
                [
                    {
                        "Cluster": c.cluster_id,
                        "Pattern": c.pattern,
                        "Accounts": c.size,
                        "Score": round(c.score, 3),
                        "Mean edge": c.score_components["mean_edge_weight"],
                        "Density": c.score_components["density"],
                        "Synchronised": c.score_components["temporal_fraction"],
                        "Profile": c.score_components["profile"],
                    }
                    for c in result.cards
                ]
            )
            st.dataframe(table, hide_index=True, use_container_width=True)
        else:
            st.info("No cluster passes the current thresholds. Lower τ or the edge threshold.")
    with right:
        st.subheader("All clusters by score")
        cl = pd.DataFrame(
            [
                {"cluster": c.cluster_id, "size": c.size, "score": c.score, "flagged": c.flagged}
                for c in result.clusters
                if c.size >= 3
            ]
        )
        if not cl.empty:
            cl["status"] = np.where(cl["flagged"], "Flagged", "Not flagged")
            fig = px.scatter(
                cl,
                x="size",
                y="score",
                color="status",
                log_x=True,
                color_discrete_map={"Flagged": "#338ced", "Not flagged": UNFLAGGED_COLOR},
                hover_data={"cluster": True, "size": True, "score": ":.3f", "status": False},
                labels={"size": "Cluster size (accounts, log scale)", "score": "Cluster score"},
            )
            fig.add_hline(
                y=tau,
                line_dash="dot",
                line_color=MUTED,
                annotation_text=f"τ = {tau:.2f}",
                annotation_font_color=MUTED,
            )
            fig.update_traces(marker={"size": 10, "line": {"width": 2, "color": "#0f1115"}})
            fig.update_layout(legend_title_text="")
            st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    with st.expander("Signal edge counts and timings"):
        st.write(
            pd.DataFrame(
                {
                    "signal": ["temporal", "content", "entities"],
                    "edges": [
                        len(result.signals.temporal),
                        len(result.signals.content),
                        len(result.signals.entities),
                    ],
                    "seconds": [
                        result.signals.timings.get(k, 0.0)
                        for k in ("temporal", "content", "entities")
                    ],
                }
            )
        )

# --------------------------------------------------------------------------- network
with tabs[1]:
    st.caption(
        "Accounts in clusters of 3+, each with its strongest links. Flagged clusters are "
        "coloured, everything else is grey. Hover a node or edge for details; scroll to zoom."
    )
    if result.graph.number_of_nodes():
        components.html(network_html(result, ds, height="700px"), height=712, scrolling=False)
        legend = " ".join(
            f"<span style='margin-right:16px'><span style='display:inline-block;width:10px;"
            f"height:10px;border-radius:50%;background:{colors[c.cluster_id]};"
            f"margin-right:6px'></span>Cluster {c.cluster_id} · {c.pattern}</span>"
            for c in result.cards
        )
        st.markdown(
            legend + f"<span><span style='display:inline-block;width:10px;height:10px;"
            f"border-radius:50%;background:{UNFLAGGED_COLOR};margin-right:6px'></span>"
            "Not flagged</span>",
            unsafe_allow_html=True,
        )
    else:
        st.info("The graph is empty at this edge threshold.")

# --------------------------------------------------------------------------- clusters
posts = ds.posts
accounts = ds.accounts.set_index("account_id")
with tabs[2]:
    if not result.cards:
        st.info("No flagged clusters at the current settings.")
    for i, card in enumerate(result.cards):
        color = colors.get(card.cluster_id, UNFLAGGED_COLOR)
        with st.expander(
            f"Cluster {card.cluster_id} — {card.pattern} · {card.size} accounts · "
            f"score {card.score:.2f}",
            expanded=i == 0,
        ):
            st.markdown(
                f"<div style='border-left:4px solid {color};padding-left:12px'>{card.summary}"
                "</div>",
                unsafe_allow_html=True,
            )
            for s in card.top_signals:
                st.markdown(
                    f"<span class='ev-tag'>{s.signal}</span>{s.headline}", unsafe_allow_html=True
                )
            c1, c2 = st.columns(2)
            members = set(card.members)
            mp = posts[posts["account_id"].isin(members)].copy()
            with c1:
                mp["hour"] = pd.to_datetime(mp["ts"], unit="s", utc=True).dt.floor("h")
                hourly = mp.groupby("hour").size().reset_index(name="actions")
                fig = px.bar(
                    hourly,
                    x="hour",
                    y="actions",
                    labels={"hour": "", "actions": "Posts + reposts per hour"},
                    title="Activity timeline",
                )
                fig.update_traces(
                    marker_color=color,
                    marker_line_width=0,
                    hovertemplate="%{x|%d %b %H:00} UTC<br>%{y} actions<extra></extra>",
                )
                st.plotly_chart(
                    style_fig(fig, 280), use_container_width=True, key=f"tl{card.cluster_id}"
                )
            with c2:
                created = pd.to_datetime(
                    accounts.loc[card.members, "created_ts"], unit="s", utc=True
                )
                fig = px.histogram(
                    x=created,
                    nbins=40,
                    title="Account creation dates",
                    labels={"x": "", "count": "Accounts"},
                )
                fig.update_traces(
                    marker_color=color,
                    marker_line_width=1,
                    marker_line_color="#0f1115",
                    hovertemplate="%{x}<br>%{y} accounts<extra></extra>",
                )
                fig.update_yaxes(title_text="Accounts")
                st.plotly_chart(
                    style_fig(fig, 280), use_container_width=True, key=f"cr{card.cluster_id}"
                )
            c3, c4 = st.columns(2)
            with c3:
                st.markdown("**Top shared entities**")
                if card.top_entities:
                    st.dataframe(
                        pd.DataFrame(card.top_entities), hide_index=True, use_container_width=True
                    )
                else:
                    st.caption("No rare shared entities.")
            with c4:
                st.markdown("**Example posts**")
                for p in card.example_posts:
                    st.markdown(
                        f"<div class='post'>{p['text']}<br><small>{p['account_id']} · "
                        f"{p['timestamp']} · {p['post_id']}</small></div>",
                        unsafe_allow_html=True,
                    )
            st.markdown("**Members**")
            st.code(", ".join(card.members), language=None)

# --------------------------------------------------------------------------- timeline
with tabs[3]:
    st.caption(
        "Hourly activity per account (UTC). Rows are grouped by flagged cluster; a seeded random "
        "sample of unflagged accounts is shown at the bottom for contrast."
    )
    rows: list[tuple[str, str]] = []
    for card in result.cards:
        rows += [(m, f"Cluster {card.cluster_id}") for m in card.members]
    flagged = result.flagged_accounts
    others = sorted(set(ds.accounts["account_id"]) - flagged)
    rng = np.random.default_rng(0)
    sample = rng.choice(others, size=min(60, len(others)), replace=False) if others else []
    rows += [(m, "Unflagged sample") for m in sorted(sample)]
    if rows:
        order = [r[0] for r in rows]
        group = dict(rows)
        start = int(posts["ts"].min()) // 3600
        n_hours = int(posts["ts"].max()) // 3600 - start + 1
        sub = posts[posts["account_id"].isin(order)]
        idx = {a: i for i, a in enumerate(order)}
        grid = np.zeros((len(order), n_hours))
        np.add.at(
            grid, (sub["account_id"].map(idx).to_numpy(), (sub["ts"].to_numpy() // 3600 - start)), 1
        )
        hours = pd.to_datetime((np.arange(n_hours) + start) * 3600, unit="s", utc=True)
        labels = [f"{group[a]} · {a}" for a in order]
        fig = go.Figure(
            go.Heatmap(
                z=np.log1p(grid),
                x=hours,
                y=labels,
                colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
                customdata=grid,
                hovertemplate="%{y}<br>%{x|%d %b %H:00} UTC<br>%{customdata} actions"
                "<extra></extra>",
                colorbar={"title": "log(1+actions)"},
            )
        )
        boundaries = np.cumsum(
            pd.Series([group[a] for a in order])
            .value_counts(sort=False)
            .reindex(list(dict.fromkeys(group[a] for a in order)))
            .to_numpy()
        )
        for b in boundaries[:-1]:
            fig.add_hline(y=b - 0.5, line_color="#e8eaed", line_width=1, opacity=0.5)
        fig.update_yaxes(showticklabels=False, autorange="reversed", title="Accounts")
        style_fig(fig, 620)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            " · ".join(
                f"{g}: {n} accounts"
                for g, n in pd.Series([group[a] for a in order]).value_counts(sort=False).items()
            )
        )

# --------------------------------------------------------------------------- evaluation
with tabs[4]:
    if not metrics:
        st.info("This dataset has no ground_truth.csv, so it cannot be evaluated.")
    else:
        cols = st.columns(4)
        cols[0].metric("Precision", f"{metrics['precision']:.3f}")
        cols[1].metric("Recall", f"{metrics['recall']:.3f}")
        cols[2].metric("F1", f"{metrics['f1']:.3f}")
        hn = metrics["hard_negatives"]
        cols[3].metric("Hard-negative FP", f"{hn['false_positives']}/{hn['accounts']}")
        left, right = st.columns(2)
        with left:
            rec = pd.DataFrame(
                [
                    {
                        "campaign": k,
                        "recall": v["recall"],
                        "detected": v["detected"],
                        "accounts": v["accounts"],
                    }
                    for k, v in metrics["per_campaign_recall"].items()
                ]
            )
            fig = px.bar(
                rec,
                x="recall",
                y="campaign",
                orientation="h",
                text="recall",
                range_x=[0, 1.05],
                title="Per-campaign recall",
                hover_data={"detected": True, "accounts": True},
            )
            fig.update_traces(
                marker_color="#338ced",
                texttemplate="%{x:.2f}",
                textposition="outside",
                textfont_color=INK,
            )
            fig.update_yaxes(title="")
            st.plotly_chart(style_fig(fig, 260), use_container_width=True)
        with right:
            st.markdown("**Organic cohorts flagged (false positives)**")
            st.dataframe(
                pd.DataFrame(metrics["organic_cohorts"]).T.rename_axis("cohort").reset_index(),
                hide_index=True,
                use_container_width=True,
            )
        st.markdown(
            "**Ablation** (signals computed once; fusion, clustering and scoring "
            "re-run per variant)"
        )
        st.dataframe(pd.DataFrame(metrics["ablation"]), hide_index=True, use_container_width=True)
        st.markdown("**Flagged cluster composition**")
        st.dataframe(
            pd.DataFrame(metrics["cluster_purity"]), hide_index=True, use_container_width=True
        )
