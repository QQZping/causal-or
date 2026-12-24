"""Shared synthetic data-generating processes for the unit tests."""

from __future__ import annotations

import numpy as np


def confounded_linear(n=4000, seed=0, tau=2.0, p=4):
    """Confounded observational data with a constant ATE.

    X ~ N(0, I); e(X) = sigmoid(0.6 * x0 - 0.4 * x1); y(0) = 1 + x0 + 0.5 x1 - 0.3 x2 + eps,
    y(1) = y(0) + tau. Because treatment depends on x0 and x0 affects y, naive difference in
    means is biased upward while IPW / AIPW / regression adjustment recover tau.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    e = 1.0 / (1.0 + np.exp(-(0.6 * X[:, 0] - 0.4 * X[:, 1])))
    T = (rng.uniform(size=n) < e).astype(float)
    y0 = 1.0 + X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2] + rng.normal(scale=1.0, size=n)
    y = y0 + tau * T
    return X, T, y, tau, e


def heterogeneous(n=6000, seed=0, p=3):
    """Confounded data with CATE tau(x) = 1 + x0 + 0.5 * max(x1, 0)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    e = 1.0 / (1.0 + np.exp(-(0.3 * X[:, 0] + 0.2 * X[:, 1])))
    T = (rng.uniform(size=n) < e).astype(float)
    tau = 1.0 + X[:, 0] + 0.5 * np.maximum(X[:, 1], 0.0)
    y0 = 2.0 + 0.5 * X[:, 0] - 0.8 * X[:, 1] + 0.4 * X[:, 2] + rng.normal(scale=0.5, size=n)
    y = y0 + tau * T
    return X, T, y, tau, e
