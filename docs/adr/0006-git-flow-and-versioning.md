# ADR 0006 — Git flow branching, semantic versioning and release checklist

- Status: accepted
- Date: 2026-12-24

## Context

The project is developed as a sequence of small, reviewable increments with a clear
history: what changed in each version, which experiments were tried and abandoned, and
how a hotfix was validated. A single `main` branch with squashed commits would hide that
story, and long-lived `develop`-only development would make releases untestable points in
time.

## Decision

Adopt a lightweight Git flow:

- `main` holds released code only. Every commit on `main` is a merge commit from a
  `release/*` or `hotfix/*` branch and is tagged `vMAJOR.MINOR.PATCH` with an annotated
  tag.
- `develop` is the integration branch. Feature branches (`feature/<topic>`) branch from
  `develop`, are merged back with `--no-ff`, and are never deleted so the history keeps
  the topic names.
- `release/vX.Y` branches are cut from `develop`, bump the version in `pyproject.toml`,
  `causal_or/__init__.py` and `CITATION.cff`, update `CHANGELOG.md`, add release notes
  under `docs/releases/`, regenerate benchmark artefacts, and merge into `main`. `main`
  is then merged back into `develop` so the version bump is not lost.
- `hotfix/vX.Y.Z-topic` branches are cut from `main` at the affected tag, contain the
  minimal fix plus a regression test, are merged into `main` (tagged) and back-merged
  into `develop`.
- `experiment/<topic>` branches explore ideas that may never be merged. They are pushed
  so the attempt is recorded, but `main` never depends on them.

## Release checklist

1. All tests green on the feature branch (`python -m unittest discover -s tests -t .`).
2. Version bumped in the three files listed above.
3. `CHANGELOG.md` entry added under the new version with links updated.
4. `docs/releases/vX.Y.Z.md` written.
5. Benchmarks regenerated (`python scripts/run_benchmarks.py`) and the dashboard rebuilt
   (`python scripts/build_dashboard.py`).
6. Annotated tag on the merge commit on `main`.
7. `main` back-merged into `develop`.

## Consequences

- The history reads as a timeline of capabilities, fixes and experiments.
- Release preparation is mechanical; forgetting a version file shows up as a test or
  benchmark metadata mismatch.
- Merge commits are intentionally preserved (`--no-ff` everywhere) even though a linear
  history would be shorter.
