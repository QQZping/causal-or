#!/usr/bin/env python3
"""Prototype: tabular Q-learning dispatcher for a dynamic single-machine queue.

Environment: jobs arrive during processing (Poisson rate lam, processing times uniform
1..pmax, weights 1..3). When the machine is free the scheduler picks one waiting job with
one of four dispatching actions (SPT, WSPT, EDD, LPT); the job runs to completion and the
reward is minus the weighted waiting cost it accumulated (-w * waiting_time). The state is
a coarse bucket of (queue length, oldest-job slack): 3 x 2 = 6 states. Q-learning with
epsilon-greedy explores which dispatching rule suits which congestion regime.

This is a small bandit-like sanity experiment, not a scheduling research contribution.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class DynamicQueue:
    def __init__(self, lam=0.35, pmax=6, horizon=120, seed=0):
        self.lam, self.pmax, self.horizon, self.rng = lam, pmax, horizon, np.random.default_rng(seed)

    def _arrivals(self, start, end):
        jobs = []
        t = start
        while True:
            t += self.rng.exponential(1.0 / self.lam)
            if t >= end:
                break
            p = int(self.rng.integers(1, self.pmax + 1))
            w = int(self.rng.integers(1, 4))
            d = t + p + int(self.rng.integers(0, 8))
            jobs.append([t, p, w, d])
        return jobs

    def state_id(self, queue, now):
        qlen = 0 if len(queue) <= 1 else (1 if len(queue) <= 4 else 2)
        if queue:
            slack = min(j[3] - now for j in queue)
            tight = 1 if slack <= 4 else 0
        else:
            tight = 0
        return qlen * 2 + tight

    def run(self, policy):
        """policy(queue, now) -> index into queue."""
        rng_state = self.rng.bit_generator.state
        queue, now, total_cost, done = [], 0.0, 0.0, 0
        pending = self._arrivals(0.0, self.horizon)
        pi = 0
        while pi < len(pending) or queue:
            if not queue:
                now = max(now, pending[pi][0])
            while pi < len(pending) and pending[pi][0] <= now:
                queue.append(pending[pi])
                pi += 1
            k = policy(queue, now)
            arr, p, w, d = queue.pop(k)
            total_cost += w * (now - arr)
            now += p
            done += 1
        self.rng.bit_generator.state = rng_state
        return total_cost


def rule_policy(name):
    def pick(q, now):
        if name == "spt":
            return int(np.argmin([j[1] for j in q]))
        if name == "wspt":
            return int(np.argmin([j[1] / j[2] for j in q]))
        if name == "edd":
            return int(np.argmin([j[3] for j in q]))
        if name == "lpt":
            return int(np.argmax([j[1] for j in q]))
        return 0
    return pick


NAMES = ["spt", "wspt", "edd", "lpt"]


def main():
    env = DynamicQueue(seed=0)
    n_states, n_actions = 6, len(NAMES)
    Q = np.zeros((n_states, n_actions))
    eps, alpha, gamma = 0.15, 0.2, 0.0
    rng = np.random.default_rng(1)
    # Behaviour policy used for transitions during learning: epsilon-greedy over Q
    for episode in range(400):
        # run an episode with one-step Q updates at each decision epoch
        q, now, pending, pi = [], 0.0, env._arrivals(0.0, env.horizon), 0
        while pi < len(pending) or q:
            if not q:
                now = max(now, pending[pi][0])
            while pi < len(pending) and pending[pi][0] <= now:
                q.append(pending[pi]); pi += 1
            s = env.state_id(q, now)
            a = int(rng.integers(n_actions)) if rng.uniform() < eps else int(np.argmax(Q[s]))
            k = rule_policy(NAMES[a])(q, now)
            arr, p, w, d = q.pop(k)
            reward = -w * (now - arr)
            now += p
            while pi < len(pending) and pending[pi][0] <= now:
                q.append(pending[pi]); pi += 1
            s2 = env.state_id(q, now)
            target = reward + gamma * (np.max(Q[s2]) if q or pi < len(pending) else 0.0)
            Q[s, a] += alpha * (target - Q[s, a])
        if (episode + 1) % 100 == 0:
            eps = max(0.02, eps * 0.6)
    # Evaluate on fresh seeds
    eval_envs = [DynamicQueue(seed=100 + i) for i in range(30)]
    results = {}
    for i, name in enumerate(NAMES):
        results[name] = float(np.mean([e.run(rule_policy(name)) for e in eval_envs]))

    def learned_policy(q, now):
        s = env.state_id(q, now)
        a = int(np.argmax(Q[s]))
        return rule_policy(NAMES[a])(q, now)

    results["learned_q"] = float(np.mean([e.run(learned_policy) for e in eval_envs]))
    for k, v in results.items():
        print(f"{k:10s} mean weighted waiting cost: {v:8.1f}")
    print("Q-table (rows = state, cols = spt/wspt/edd/lpt):")
    print(np.round(Q, 1))


if __name__ == "__main__":
    main()
