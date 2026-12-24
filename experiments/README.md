# Experiments (not part of the causal_or package)

Exists only on the `experiment/rl-scheduling` branch. A tabular Q-learning dispatcher for a
dynamic single-machine queue with random arrivals, compared against static dispatching
rules. Status: prototype, no package integration.

## Findings

30 evaluation episodes, mean weighted waiting cost (lower is better):

```
wspt 772.9 | learned_q 835.5 | spt 989.9 | edd 1431.8 | lpt 2319.0
```

Q-learning over a six-state bucket learns a mixed policy that clearly beats SPT and the
other static rules but still trails WSPT, which is optimal for weighted flow time on a
single machine (Smith's rule). With only four dispatch actions, a coarse state and
gamma = 0 (bandit-style updates) there is little room to add value over a known optimal
rule. To be interesting the experiment would need state-dependent control (breakdowns,
setup times, due-date slack as a real cost) where no static rule is optimal. Parked.
