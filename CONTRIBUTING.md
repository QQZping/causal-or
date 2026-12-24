# Contributing to causal-or

Thanks for considering a contribution. This project values small, reviewable, verified
increments over large pull requests.

## Development setup

```bash
git clone https://github.com/QQZping/causal-or.git
cd causal-or
python -m venv .venv && source .venv/bin/activate
pip install -e ".[viz,dev]"
make test
```

Requirements: Python 3.10+, numpy, scipy, pandas, scikit-learn, networkx.

## Workflow

The repository follows the lightweight Git flow described in
[`docs/adr/0006-git-flow-and-versioning.md`](docs/adr/0006-git-flow-and-versioning.md):

1. Branch from `develop`: `feature/<topic>` (or `hotfix/<version>-<topic>` from `main`).
2. Keep commits focused and write imperative commit subjects
   (`feat(causal): ...`, `fix(ops): ...`, `docs: ...`, `test: ...`, `chore(release): ...`).
3. Add or update tests with every behaviour change. Tests use `unittest` only:
   `python -m unittest discover -s tests -t .`.
4. Open a pull request into `develop` and make sure CI is green.

## What makes a good change here

- **Verify against an independent reference.** A new solver needs a test against a closed
  form, brute force, an exact DP, or a simulation. A new estimator needs a test on a
  synthetic dataset with known truth (`causal_or.datasets`).
- **Return rich results, not bare tuples.** Add a dataclass with `summary()` (and
  `to_dict()` where it may be serialised).
- **Raise `ValueError` for invalid input** with a specific message; do not silently coerce.
- **Seed every stochastic step** and keep runs deterministic for a fixed seed.
- **Keep benchmark rows JSON-serialisable** (plain floats/ints/strings, no numpy scalars).
- **Document the math** you implemented in the matching file under `docs/math/` and
  reference the implementation and its test.

## Adding things

| You want to add | Where |
| --- | --- |
| Causal estimator | new module in `causal_or/causal/`, export in `__init__.py`, add to `estimator_registry()` and `ESTIMATE_METHODS` |
| OR model | new function/class in `causal_or/ops/`, export in `ops/__init__.py`, add a verification row in `eval/benchmark.py` |
| Prescriptive policy | module in `causal_or/prescriptive/`, add a study row in `benchmark_prescriptive()` |
| Dataset | generator in `datasets/generators.py` + `GENERATORS`, with `truth` keys |
| CLI command | subparser in `cli.py` with a handler returning an exit code |

## Benchmark artefacts

If your change affects benchmark numbers, regenerate and commit them together with the
code:

```bash
python scripts/run_benchmarks.py
python scripts/build_dashboard.py
```

## Code style

- Type hints on public functions; docstrings in numpydoc-like form for public classes.
- NumPy/scipy imports at module level; sklearn/networkx imports inside the function that
  needs them (keeps import time low).
- No network access, no hidden global state, no prints from library code (CLI prints only).

## Reporting issues

Include the version (`causal-or --version`), a minimal reproducer, and the expected vs
actual behaviour. For statistical issues, state the estimand and identifying assumptions
you have in mind.
