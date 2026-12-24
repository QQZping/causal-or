#!/usr/bin/env python3
"""Example 01: confounding is real - compare naive difference with adjusted estimators.

Run: python examples/01_aipw_vs_naive.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.causal import AIPWEstimator, IPWEstimator, TLearner, XLearner, naive_difference
from causal_or.datasets import load


def main() -> None:
    ds = load("factory_energy", n=3000, seed=0)
    X, T, y = ds.as_arrays()
    truth = ds.truth["ate"]
    print(f"dataset: {ds.name} | n = {len(ds)} | true ATE = {truth:.3f}")
    print(f"naive difference in means          : {naive_difference(T, y).estimate:7.3f}")
    for name, est in [
        ("IPW (Hajek)", IPWEstimator(estimand="ATE")),
        ("AIPW", AIPWEstimator(estimand="ATE")),
        ("AIPW cross-fitted", AIPWEstimator(estimand="ATE", n_folds=5)),
        ("T-learner", TLearner()),
        ("X-learner", XLearner()),
    ]:
        res = est.fit(X, T, y).estimate()
        lo, hi = res.ci
        print(f"{name:35s}: {res.estimate:7.3f}  CI [{lo:6.3f}, {hi:6.3f}]  error {res.estimate - truth:+.3f}")

    xl = XLearner().fit(X, T, y)
    cate = xl.predict_cate(X)
    corr = float(((cate - cate.mean()) * (ds.truth["cate"] - ds.truth["cate"].mean())).mean()
                 / (cate.std() * ds.truth["cate"].std()))
    print(f"\nX-learner CATE correlation with the true effect: {corr:.3f}")


if __name__ == "__main__":
    main()
