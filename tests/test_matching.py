import unittest

import numpy as np

from causal_or.causal import NearestNeighborMatching
from tests._utils import confounded_linear, heterogeneous


class TestMatching(unittest.TestCase):
    def test_att_close_to_truth_propensity_metric(self):
        X, T, y, tau, _ = confounded_linear(n=4000, seed=10)
        est = NearestNeighborMatching(k=3, caliper=0.2, seed=1).fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, tau, delta=0.25)
        self.assertGreater(est.detail["match_rate"], 0.9)
        self.assertEqual(est.estimand, "ATT")
        self.assertEqual(est.method, "nn-matching-propensity")
        self.assertGreater(est.se, 0)

    def test_heterogeneous_att_matches_sample_att(self):
        X, T, y, tau, _ = heterogeneous(n=5000, seed=11)
        matcher = NearestNeighborMatching(k=1, caliper=0.3, metric="mahalanobis", seed=2)
        est = matcher.fit(X, T, y).estimate()
        truth = float(tau[T == 1].mean())
        self.assertAlmostEqual(est.estimate, truth, delta=0.25)
        self.assertEqual(matcher.metric, "mahalanobis")

    def test_caliper_trades_matches_for_balance(self):
        X, T, y, tau, _ = confounded_linear(n=2500, seed=12)
        loose = NearestNeighborMatching(caliper=5.0, seed=0).fit(X, T, y).estimate()
        tight = NearestNeighborMatching(caliper=0.02, seed=0).fit(X, T, y).estimate()
        self.assertGreaterEqual(loose.detail["match_rate"], tight.detail["match_rate"])
        self.assertLessEqual(tight.detail["n_matched_treated"], loose.detail["n_matched_treated"])

    def test_without_replacement_uses_unique_controls(self):
        X, T, y, _, _ = confounded_linear(n=800, seed=13)
        m = NearestNeighborMatching(k=1, replace=False, caliper=None, seed=0).fit(X, T, y)
        used = [c[0] for _, c in m.matched_ids_]
        self.assertEqual(len(used), len(set(used)))
        self.assertEqual(m.estimate().detail["n_control_used"], len(used))

    def test_impossible_caliper_raises(self):
        X, T, y, _, _ = confounded_linear(n=300, seed=14)
        with self.assertRaises(ValueError):
            NearestNeighborMatching(caliper=1e-9).fit(X, T, y)

    def test_validation(self):
        with self.assertRaises(ValueError):
            NearestNeighborMatching(k=0)
        with self.assertRaises(ValueError):
            NearestNeighborMatching(metric="cosine")
        with self.assertRaises(ValueError):
            NearestNeighborMatching(estimand="ATE")
        with self.assertRaises(ValueError):
            NearestNeighborMatching(caliper=-1)
        with self.assertRaises(RuntimeError):
            NearestNeighborMatching().estimate()

    def test_bootstrap_reproducible(self):
        X, T, y, _, _ = confounded_linear(n=600, seed=15)
        a = NearestNeighborMatching(seed=7).fit(X, T, y).estimate()
        b = NearestNeighborMatching(seed=7).fit(X, T, y).estimate()
        self.assertEqual(a.se, b.se)
        self.assertIn("ATT", a.summary())


if __name__ == "__main__":
    unittest.main()
