## What does this change?

<!-- One or two sentences, plus a link to the issue if there is one. -->

## How was it tested?

- [ ] `make lint` passes
- [ ] `make test` passes
- [ ] `swarmtrace run-all --seed 42` still meets the acceptance criteria (F1 ≥ 0.85, per-campaign recall ≥ 0.8, hard-negative FP ≤ 5%)

## Detection changes (only if signals, weights or thresholds changed)

<!-- Paste the before/after metrics and `swarmtrace benchmark` output on held-out seeds. -->

## Checklist

- [ ] No real people, organisations or account data were added
- [ ] Detection code does not read `ground_truth.csv`
- [ ] README / docs numbers come from a real run
- [ ] `CHANGELOG.md` updated under **Unreleased**
