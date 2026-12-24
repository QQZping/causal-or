#!/usr/bin/env python3
"""Prototype: DML partially linear model with kernel-ridge (GP) nuisance learners.

The package's DoubleMLPLR accepts any scikit-learn style regressor, but no kernel method
ships with a default. This experiment implements an RBF kernel-ridge regressor with a
closed-form solve (O(n^3), fine for n <= ~1500) and plugs it into the same cross-fitted
residual-on-residual estimator. It checks whether a nonparametric nuisance learner is
worth shipping as an optional default for smooth engineering response surfaces.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class KernelRidge:
    """RBF kernel ridge regression with intercept handled by centring."""

    def __init__(self, gamma=None, lam=1e-2):
        self.gamma = gamma
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.xm_ = X.mean(axis=0)
        self.ym_ = float(y.mean())
        Xc = X - self.xm_
        self.X_ = Xc
        n, d = Xc.shape
        gamma = self.gamma or 1.0 / max(d * Xc.var(), 1e-9)
        self.gamma_ = gamma
        sq = ((Xc[:, None, :] - Xc[None, :, :]) ** 2).sum(axis=2)
        K = np.exp(-gamma * sq) + self.lam * np.eye(n)
        self.alpha_ = cho_solve(cho_factor(K), y - self.ym_)
        return self

    def predict(self, X):
        Xc = np.asarray(X, float) - self.xm_
        sq = ((Xc[:, None, :] - self.X_[None, :, :]) ** 2).sum(axis=2)
        return self.ym_ + np.exp(-self.gamma_ * sq) @ self.alpha_


def cross_fit_residual(X, target, factory, n_folds=5, seed=0):
    n = X.shape[0]
    idx = np.random.default_rng(seed).permutation(n)
    resid = np.zeros(n)
    for fold in np.array_split(idx, n_folds):
        mask = np.ones(n, bool)
        mask[fold] = False
        m = factory().fit(X[mask], target[mask])
        resid[fold] = target[fold] - m.predict(X[fold])
    return resid


def dml_theta(X, T, y, factory, n_folds=5, seed=0):
    t_res = cross_fit_residual(X, T, factory, n_folds, seed + 1)
    y_res = cross_fit_residual(X, y, factory, n_folds, seed + 2)
    theta = float(t_res @ y_res / (t_res @ t_res))
    eps = y_res - theta * t_res
    se = float(np.sqrt(np.mean(eps ** 2) / (t_res @ t_res)))
    return theta, se


def make_data(n=700, seed=0, theta=1.2):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 2))
    m = 0.5 * np.sin(1.5 * X[:, 0]) + 0.4 * X[:, 1] ** 2
    T = m + rng.normal(scale=0.4, size=n)
    g = 2.0 * np.cos(X[:, 0]) + 1.5 * X[:, 1] ** 2
    y = theta * T + g + rng.normal(scale=0.5, size=n)
    return X, T, y, theta


def main():
    reps = 12
    err_ridge, err_gp = [], []
    for r in range(reps):
        X, T, y, theta = make_data(n=600, seed=r)
        # linear ridge DML (what ships today with model=None)
        from causal_or.causal.dml import DoubleMLPLR
        est_r = DoubleMLPLR(n_folds=5, seed=r).fit(X, T, y).estimate().estimate
        est_g, se_g = dml_theta(X, T, y, lambda: KernelRidge(lam=3e-3), n_folds=5, seed=r)
        err_ridge.append(est_r - theta)
        err_gp.append(est_g - theta)
    print(f"theta = 1.2, n = 600, {reps} replications, nonlinear m(x), g(x)")
    print(f"ridge DML : bias {np.mean(err_ridge):+.4f}  rmse {np.sqrt(np.mean(np.square(err_ridge))):.4f}")
    print(f"kernel DML: bias {np.mean(err_gp):+.4f}  rmse {np.sqrt(np.mean(np.square(err_gp))):.4f}")


if __name__ == "__main__":
    main()
