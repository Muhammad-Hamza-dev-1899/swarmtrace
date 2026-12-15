# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-10

### Added
- `swarmtrace explain <account>`: a per-account explanation covering cluster membership, the
  strongest links with per-signal contributions, profile indicators and a templated summary.
  `--json` gives machine-readable output.
- `swarmtrace export`: an analyst briefing in Markdown (`evidence_cards.md`) and graph exports
  in GEXF (Gephi) and GraphML (Cytoscape, yEd) with cluster, flag and per-signal attributes.
- `swarmtrace sweep`: threshold sensitivity for the cluster-score threshold τ and the edge
  threshold, written to `sweep.md` / `sweep.json`, including the stable τ range.
- `swarmtrace benchmark`: robustness on held-out generator seeds (replaces
  `scripts/robustness.py`).
- `swarmtrace validate`: dataset sanity checks (duplicate ids, dangling or time-travelling
  reposts, negative counts, unknown campaign labels).
- Dashboard: a new **Investigate** tab for account-level lookup, a τ-sensitivity chart in
  **Evaluation**, and download buttons for the briefing, evidence cards and GEXF graph.
- `run-all` now also writes `sweep.md`, `evidence_cards.md` and `graph.gexf`.
- GitHub Pages workflow that publishes the HTML report, plus a CI matrix for Python 3.11 and
  3.12 and an acceptance-criteria gate.
- Community files: contributing guide, code of conduct, security policy, issue and PR templates,
  Dependabot, pre-commit, citation metadata.
- Documentation: methodology, data format, evaluation and CLI reference pages.

### Changed
- The HTML report template now autoescapes all values, and the dashboard escapes post text
  before rendering it as HTML.

## [0.1.0] - 2026-12-09

### Added
- Synthetic world generator with three planted campaigns (synchronised amplifier, copypasta,
  hashtag hijack) and hard-negative organic cohorts.
- Four coordination signals: temporal co-action, near-duplicate content (MinHash LSH),
  shared rare entities, and profile suspicion.
- Weighted edge fusion, Louvain clustering, cluster scoring and templated evidence cards.
- Evaluation with P/R/F1, per-campaign recall, hard-negative false positives and an ablation.
- Typer CLI, self-contained HTML report, Streamlit dashboard, Docker image and compose
  services, and CI.

[Unreleased]: https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Muhammad-Hamza-dev-1899/swarmtrace/releases/tag/v0.1.0
