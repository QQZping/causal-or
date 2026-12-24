"""Finite Markov decision processes: value iteration, policy iteration and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class MDPResult:
    V: np.ndarray
    policy: np.ndarray
    iterations: int
    residual: float
    method: str

    def summary(self) -> str:
        pol = ", ".join(f"{s}->{int(self.policy[s])}" for s in range(self.policy.size))
        return (
            f"MDP {self.method}: {self.V.size} states, {self.iterations} iterations, "
            f"residual {self.residual:.2e}; V={np.round(self.V, 4).tolist()}; policy {pol}"
        )


class MDP:
    """Discounted finite MDP with known transitions ``P[s, a, s']`` and rewards.

    Rewards may be given per state-action ``R[s, a]`` or per transition
    ``R[s, a, s']`` (the latter is collapsed to its expectation under ``P``). The
    discount factor must satisfy ``0 <= gamma < 1``.
    """

    def __init__(self, transitions: Any, rewards: Any, gamma: float = 0.95):
        P = np.asarray(transitions, dtype=float)
        if P.ndim != 3 or P.shape[0] != P.shape[2]:
            raise ValueError("transitions must have shape (states, actions, states)")
        S, A, S2 = P.shape
        if S < 1 or A < 1:
            raise ValueError("need at least one state and one action")
        if np.any(~np.isfinite(P)) or np.any(P < -1e-12):
            raise ValueError("transition probabilities must be finite and non-negative")
        if not np.allclose(P.sum(axis=2), 1.0, atol=1e-6):
            raise ValueError("transition probabilities must sum to 1 over next states")
        R = np.asarray(rewards, dtype=float)
        if R.shape == (S, A):
            R_sa = R
        elif R.shape == (S, A, S):
            R_sa = np.sum(P * R, axis=2)
        else:
            raise ValueError("rewards must have shape (states, actions) or (states, actions, states)")
        if np.any(~np.isfinite(R_sa)):
            raise ValueError("rewards must be finite")
        if not (0.0 <= gamma < 1.0):
            raise ValueError("gamma must lie in [0, 1)")
        self.P = P
        self.R = R_sa
        self.gamma = float(gamma)
        self.n_states, self.n_actions = S, A

    # ------------------------------------------------------------------
    def q_values(self, V: np.ndarray) -> np.ndarray:
        """Action-value matrix ``Q[s, a] = R[s, a] + gamma * sum_s' P V``."""
        V = np.asarray(V, dtype=float)
        return self.R + self.gamma * self.P @ V

    def evaluate_policy(self, policy: Any) -> np.ndarray:
        """Solve ``V = R_pi + gamma P_pi V`` exactly for a deterministic policy."""
        pol = np.asarray(policy, dtype=int).reshape(-1)
        if pol.size != self.n_states or np.any(pol < 0) or np.any(pol >= self.n_actions):
            raise ValueError("policy must give one valid action per state")
        P_pi = self.P[np.arange(self.n_states), pol, :]
        r_pi = self.R[np.arange(self.n_states), pol]
        A = np.eye(self.n_states) - self.gamma * P_pi
        return np.linalg.solve(A, r_pi)

    def value_iteration(self, tol: float = 1e-10, max_iter: int = 10_000) -> MDPResult:
        """Value iteration with sup-norm stopping criterion."""
        if tol <= 0:
            raise ValueError("tol must be positive")
        V = np.zeros(self.n_states)
        residual = float("inf")
        it = 0
        for it in range(1, max_iter + 1):
            Q = self.q_values(V)
            V_new = Q.max(axis=1)
            residual = float(np.max(np.abs(V_new - V)))
            V = V_new
            if residual < tol:
                break
        policy = np.argmax(self.q_values(V), axis=1).astype(int)
        return MDPResult(V=V, policy=policy, iterations=it, residual=residual, method="value_iteration")

    def policy_iteration(self, max_iter: int = 1000, tol: float = 1e-10) -> MDPResult:
        """Howard policy iteration: alternate exact evaluation and greedy improvement."""
        policy = np.zeros(self.n_states, dtype=int)
        evaluations = 0
        it = 0
        for it in range(1, max_iter + 1):
            V = self.evaluate_policy(policy)
            evaluations += 1
            Q = self.q_values(V)
            new_policy = np.argmax(Q, axis=1).astype(int)
            # keep the current action on ties to guarantee finite termination
            current_best = Q[np.arange(self.n_states), policy]
            best = Q[np.arange(self.n_states), new_policy]
            improve = best > current_best + tol
            if not improve.any():
                residual = float(np.max(np.abs(V - Q.max(axis=1))))
                return MDPResult(V=V, policy=policy, iterations=it, residual=residual,
                                 method=f"policy_iteration({evaluations} evaluations)")
            policy = np.where(improve, new_policy, policy)
        V = self.evaluate_policy(policy)
        return MDPResult(V=V, policy=policy, iterations=it, residual=float("nan"), method="policy_iteration(limit)")

    def solve(self, method: str = "pi", tol: float = 1e-10) -> MDPResult:
        """Dispatch to ``"vi"`` (value iteration) or ``"pi"`` (policy iteration)."""
        if method == "vi":
            return self.value_iteration(tol=tol)
        if method == "pi":
            return self.policy_iteration(tol=tol)
        raise ValueError("method must be 'vi' or 'pi'")
