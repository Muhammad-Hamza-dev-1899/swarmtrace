# Contributing to SwarmTrace

Thanks for your interest in improving SwarmTrace! This project aims to be a clear, honest and
well-tested reference for **explainable** coordinated-behaviour detection, so contributions
that improve correctness, explanations, evaluation rigour or documentation are especially
welcome.

## Ground rules

- **Synthetic and fictional data only.** Never add real account data, scraped content, or the
  names of real people, organisations or politicians, not even in tests or examples.
- **No ground-truth leakage.** Detection code (`signals/`, `graph.py`, `scoring.py`,
  `pipeline.py`) must never read `ground_truth.csv`. Only `evaluate.py`, `benchmark.py` and the
  dashboard's Evaluation tab may use labels.
- **Never invent numbers.** If a change affects detection, re-run `swarmtrace run-all --seed 42`
  and `swarmtrace benchmark`, and update the README tables with the real output.
- **Determinism.** Every random step must be seeded; the same seed must give byte-identical
  files.
- **Performance.** `swarmtrace run-all` must stay under 90 s on a laptop CPU. Avoid O(n²) loops
  over all account pairs; use bucketing, LSH or inverted indexes.

## Development setup

```bash
git clone https://github.com/Muhammad-Hamza-dev-1899/swarmtrace.git
cd swarmtrace
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pre-commit install        # optional: ruff on every commit
```

## Before opening a pull request

```bash
make lint     # ruff check + ruff format --check
make test     # pytest (about 1-2 minutes)
make demo     # end-to-end run on seed 42
```

1. Add or update tests for any behaviour change. Each signal needs a tiny hand-built fixture
   where it fires and a random organic fixture where it stays quiet.
2. Keep functions typed and documented (Google-style docstrings with the formula when there is
   one).
3. Update `CHANGELOG.md` under **Unreleased**.
4. If you change a threshold or weight, say why in the PR, and include the `benchmark` output
   on held-out seeds (not only seed 42).

## Adding a new signal

1. Create `src/swarmtrace/signals/<name>.py` returning an edge table `a, b, <name>, ...` with
   `a < b` and weights in `[0, 1]`.
2. Register it in `signals/__init__.py` (`EDGE_SIGNALS`, `SignalBundle`, `compute_signals`).
3. Add its fusion weight to `config/default.yaml` **and** `config.py` (a test keeps them in
   sync).
4. Add an evidence line in `scoring.EvidenceBuilder` so cards can cite it.
5. Add fixtures and tests, then report the ablation table in the PR.

## Commit messages

Use short imperative subjects (`Add cosine entity weighting`, `Fix bucket edge case`). Keep
unrelated changes in separate commits.

## Code of conduct

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
