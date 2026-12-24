#!/usr/bin/env python3
"""Prototype: Bayesian optimization of process set-points (GP + expected improvement).

The idea: keep a cheap surrogate (Gaussian process with RBF kernel) of the unknown
response surface and pick each new set-point by maximising expected improvement. With
30 evaluations the optimizer should land near the optimum of a noisy 2-D surface where
random search is still far away.

Why it lives on an experiment branch: the prescriptive layer currently optimizes models
that are already estimated (causal effects, demand). Bayesian optimisation would add a
sequential design loop (update the causal/dose-response model after each experiment) that
needs careful safety constraints (operating envelopes, ramp limits) before it can ship.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class GP:
    def __init__(self, length_scale=0.35, signal=1.0, noise=1e-3):
        self.ell = length_scale
        self.signal = signal
        self.noise = noise

    def _kernel(self, A, B):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
        return self.signal ** 2 * np.exp(-0.5 * d2 / self.ell ** 2)

    def fit(self, X, y):
        self.X = np.asarray(X, float)
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y)) or 1.0
        ys = (np.asarray(y, float) - self.y_mean) / self.y_std
        K = self._kernel(self.X, self.X) + self.noise * np.eye(len(self.X))
        self.L = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.L, ys)
        return self

    def predict(self, Xs):
        Xs = np.asarray(Xs, float)
        Ks = self._kernel(self.X, Xs)
        mean = Ks.T @ self.alpha
        v = cho_solve(self.L, Ks)
        var = np.maximum(self.signal ** 2 - np.sum(Ks * v, axis=0), 1e-12)
        return mean * self.y_std + self.y_mean, np.sqrt(var) * self.y_std


def expected_improvement(mu, sigma, best, xi=0.01):
    imp = mu - best - xi
    z = imp / np.maximum(sigma, 1e-12)
    return imp * norm.cdf(z) + sigma * norm.pdf(z)


def bayes_opt(f, bounds, n_init=8, n_iter=32, seed=0, length_scale=0.18, n_candidates=8000):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    X = lo + (hi - lo) * rng.uniform(size=(n_init, lo.size))
    y = np.array([f(x) for x in X])
    history = list(y)
    for _ in range(n_iter):
        gp = GP(length_scale=length_scale).fit(X, y)
        cand = lo + (hi - lo) * rng.uniform(size=(n_candidates, lo.size))
        mu, sigma = gp.predict(cand)
        ei = expected_improvement(mu, sigma, float(np.max(y)))
        x_new = cand[int(np.argmax(ei))]
        y_new = f(x_new)
        X = np.vstack([X, x_new])
        y = np.append(y, y_new)
        history.append(y_new)
    best_idx = int(np.argmax(y))
    return X[best_idx], float(y[best_idx]), np.asarray(history)


def main():
    # synthetic "yield" surface over four set-points in [-2, 2]^4 (maximise): an
    # anisotropic quadratic with measurement noise. 30 random trials in four dimensions
    # rarely get close; a GP surrogate with expected improvement should.
    optimum = np.array([0.8, -0.6, 0.5, -0.4])
    weights = np.array([2.0, 3.0, 2.5, 1.5])
    rng_noise = np.random.default_rng(123)

    def f(x):
        base = 10.0 - float(np.sum(weights * (np.asarray(x) - optimum) ** 2))
        return float(base + rng_noise.normal(scale=0.03))

    bounds = ([-2.0] * 4, [2.0] * 4)
    bo_results, rand_results = [], []
    for seed in (0, 1, 2):
        x_best, y_best, hist = bayes_opt(f, bounds, seed=seed)
        rng = np.random.default_rng(100 + seed)
        rand_x = -2.0 + 4.0 * rng.uniform(size=(32, 4))
        rand_best = max(f(x) for x in rand_x)
        bo_results.append(y_best)
        rand_results.append(rand_best)
        print(f"seed {seed}: BO(40 trials) best {y_best:.3f} at {np.round(x_best, 2)} | "
              f"random(32 trials) best {rand_best:.3f} | true optimum 10.0 at {optimum}")
    print(f"mean best: BO {np.mean(bo_results):.3f} vs random {np.mean(rand_results):.3f}")


if __name__ == "__main__":
    main()
