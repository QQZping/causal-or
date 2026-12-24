#!/usr/bin/env python3
"""Prototype randomized causal-tree ensemble (NOT part of causal_or).

Implements a simplified causal forest:
- each tree draws a bootstrap-free subsample and a random subset of features at every node;
- splits maximise between-child heterogeneity of the treatment effect:
      score = n_L (tau_L - tau_parent)^2 + n_R (tau_R - tau_parent)^2
- leaf effects are simple treated-minus-control mean differences.

Known gaps before this could become a real estimator: no honesty (same data chooses splits
and estimates leaf effects, which biases toward extreme effects), no subsampling-based
variance estimator, no honesty/infinitesimal-jackknife confidence intervals, no
propensity weighting, no tuning of min_leaf / mtry. That is exactly why it lives on an
experiment branch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _leaf_effect(T: np.ndarray, y: np.ndarray) -> float:
    m1 = T == 1
    n1 = int(m1.sum())
    n0 = int((~m1).sum())
    if n1 == 0 or n0 == 0:
        return 0.0
    return float(y[m1].mean() - y[~m1].mean())


def _fit_tree(X, T, y, idx, depth, max_depth, min_leaf, mtry, rng):
    tau = _leaf_effect(T[idx], y[idx])
    n = idx.size
    if depth >= max_depth or n < 2 * min_leaf:
        return {"leaf": True, "value": tau}
    features = rng.choice(X.shape[1], size=min(mtry, X.shape[1]), replace=False)
    best = None
    parent_score = n * tau * tau
    for f in features:
        vals = np.unique(np.quantile(X[idx, f], np.linspace(0.1, 0.9, 9)))
        for thr in vals:
            left_mask = X[idx, f] <= thr
            nl = int(left_mask.sum())
            nr = n - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            il, ir = idx[left_mask], idx[~left_mask]
            tl, tr = _leaf_effect(T[il], y[il]), _leaf_effect(T[ir], y[ir])
            score = nl * (tl - tau) ** 2 + nr * (tr - tau) ** 2
            if best is None or score > best[0]:
                best = (score, f, float(thr), il, ir)
    if best is None or best[0] <= parent_score * 1e-6:
        return {"leaf": True, "value": tau}
    _, f, thr, il, ir = best
    return {
        "leaf": False, "feature": f, "threshold": thr,
        "left": _fit_tree(X, T, y, il, depth + 1, max_depth, min_leaf, mtry, rng),
        "right": _fit_tree(X, T, y, ir, depth + 1, max_depth, min_leaf, mtry, rng),
    }


def _predict_tree(node, x) -> float:
    while not node["leaf"]:
        node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
    return node["value"]


class CausalForest:
    def __init__(self, n_trees=40, max_depth=4, min_leaf=25, subsample=0.6, mtry=None, seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.subsample = subsample
        self.mtry = mtry
        self.seed = seed

    def fit(self, X, T, y):
        X, T, y = np.asarray(X, float), np.asarray(T, float), np.asarray(y, float)
        rng = np.random.default_rng(self.seed)
        n, p = X.shape
        mtry = self.mtry or max(1, int(np.sqrt(p)))
        self.trees_ = []
        for _ in range(self.n_trees):
            idx = rng.choice(n, size=int(self.subsample * n), replace=False)
            if len(np.unique(T[idx])) < 2:
                continue
            self.trees_.append(_fit_tree(X, T, y, idx, 0, self.max_depth, self.min_leaf, mtry, rng))
        return self

    def predict_cate(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.array([np.mean([_predict_tree(t, x) for t in self.trees_]) for x in X])


def main():
    from causal_or.causal import TLearner
    from causal_or.causal import qini_coefficient
    from causal_or.datasets import load

    ds = load("maintenance_uplift", n=4000, seed=0)
    X, T, y = ds.as_arrays()
    true = ds.truth["cate"]
    split = 3000
    cf = CausalForest(n_trees=40, seed=0).fit(X[:split], T[:split], y[:split])
    cate_cf = cf.predict_cate(X[split:])
    tl = TLearner().fit(X[:split], T[:split], y[:split])
    cate_tl = tl.predict_cate(X[split:])
    pehe = lambda a: float(np.sqrt(np.mean((a - true[split:]) ** 2)))
    print(f"holdout PEHE  causal forest: {pehe(cate_cf):.4f}   T-learner: {pehe(cate_tl):.4f}")
    print(f"holdout Qini  causal forest: {qini_coefficient(cate_cf, T[split:], y[split:]):.2f}   "
          f"T-learner: {qini_coefficient(cate_tl, T[split:], y[split:]):.2f}")


if __name__ == "__main__":
    main()
