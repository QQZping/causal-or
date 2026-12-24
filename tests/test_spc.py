import unittest

import numpy as np

from causal_or.ops import (
    SHEWHART_CONSTANTS,
    c_chart,
    cusum_chart,
    ewma_chart,
    nelson_rules,
    p_chart,
    process_capability,
    u_chart,
    xbar_r_chart,
)


class TestShewhart(unittest.TestCase):
    def test_constants_table(self):
        self.assertEqual(len(SHEWHART_CONSTANTS), 9)
        self.assertAlmostEqual(SHEWHART_CONSTANTS[5]["A2"], 0.577)
        self.assertAlmostEqual(SHEWHART_CONSTANTS[5]["d2"], 2.326)
        self.assertAlmostEqual(SHEWHART_CONSTANTS[10]["D4"], 1.777)
        self.assertEqual(SHEWHART_CONSTANTS[4]["D3"], 0.0)

    def test_xbar_r_chart_by_hand(self):
        rng = np.random.default_rng(0)
        X = rng.normal(10.0, 1.0, size=(25, 5))
        charts = xbar_r_chart(X)
        xbar, rchart = charts["xbar"], charts["r"]
        means = X.mean(axis=1)
        ranges = X.max(axis=1) - X.min(axis=1)
        xbarbar, rbar = means.mean(), ranges.mean()
        self.assertAlmostEqual(xbar.center, xbarbar)
        self.assertAlmostEqual(rchart.center, rbar)
        np.testing.assert_allclose(xbar.ucl, xbarbar + 0.577 * rbar)
        np.testing.assert_allclose(xbar.lcl, xbarbar - 0.577 * rbar)
        np.testing.assert_allclose(rchart.ucl, 2.115 * rbar)
        np.testing.assert_allclose(rchart.lcl, 0.0)
        self.assertAlmostEqual(xbar.sigma, rbar / 2.326)
        self.assertEqual(xbar.extra["subgroup_size"], 5)
        self.assertEqual(len(xbar.violations), 0)
        self.assertEqual(len(rchart.violations), 0)
        self.assertIn("xbar", xbar.summary())

    def test_xbar_detects_shift_and_range_outlier(self):
        rng = np.random.default_rng(1)
        X = rng.normal(10.0, 1.0, size=(30, 4))
        X[20:] += 3.0  # process mean shift
        charts = xbar_r_chart(X)
        self.assertIn(20, charts["xbar"].violations)
        self.assertGreaterEqual(len(charts["xbar"].violations), 5)
        X2 = rng.normal(10.0, 1.0, size=(30, 4))
        X2[7] = [5.0, 15.0, 5.0, 15.0]  # huge range
        charts2 = xbar_r_chart(X2)
        self.assertIn(7, charts2["r"].violations)
        self.assertTrue(all(v >= 7 for v in charts2["r"].violations))

    def test_p_chart(self):
        d = np.array([5, 8, 6, 30, 4, 7], dtype=float)
        n = np.array([200, 200, 200, 200, 200, 200], dtype=float)
        res = p_chart(d, n)
        pbar = d.sum() / n.sum()
        self.assertAlmostEqual(res.center, pbar)
        z = 2.998  # ~ 3 sigma two-sided (0.27% total)
        np.testing.assert_allclose(res.ucl, pbar + z * np.sqrt(pbar * (1 - pbar) / 200), rtol=1e-3)
        self.assertIn(3, res.violations)
        self.assertIn("p-chart", res.summary())
        rng = np.random.default_rng(2)
        sizes = rng.integers(80, 400, size=20).astype(float)
        counts = rng.binomial(sizes.astype(int), 0.05).astype(float)
        res2 = p_chart(counts, sizes)
        self.assertTrue(np.all(res2.lcl >= 0))
        self.assertEqual(res2.ucl.shape, (20,))
        self.assertEqual(len(res2.violations), 0)
        with self.assertRaises(ValueError):
            p_chart([1, 2], [10])
        with self.assertRaises(ValueError):
            p_chart([5, 1], [4, 10])
        with self.assertRaises(ValueError):
            p_chart([1, 2], [0, 10])

    def test_c_and_u_charts(self):
        c = c_chart([3, 5, 4, 6, 15, 4])
        self.assertAlmostEqual(c.center, np.mean([3, 5, 4, 6, 15, 4]))
        self.assertIn(4, c.violations)
        self.assertAlmostEqual(c.extra["series"][0], 3.0)
        u = u_chart([4, 9], [2.0, 2.0])
        self.assertAlmostEqual(u.center, 13 / 4.0)
        self.assertIn("u-chart", u.summary())
        self.assertEqual(u.extra["rates"][0], 2.0)
        with self.assertRaises(ValueError):
            c_chart([1, -2])
        with self.assertRaises(ValueError):
            u_chart([1, 2], [1, 0])
        with self.assertRaises(ValueError):
            c_chart([1])


class TestEwmaCusumNelson(unittest.TestCase):
    def test_ewma_limits_and_shift(self):
        rng = np.random.default_rng(3)
        x = rng.normal(10.0, 1.0, size=40)
        res = ewma_chart(x, lam=0.2, L=3.0)
        self.assertAlmostEqual(res.center, 10.0, delta=0.3)
        self.assertTrue(np.all(np.diff(res.ucl) >= -1e-12))  # limits widen toward asymptotic
        self.assertEqual(res.extra["series"].shape, (40,))
        shifted = np.r_[rng.normal(10.0, 1.0, size=30), rng.normal(12.0, 1.0, size=30)]
        res2 = ewma_chart(shifted, lam=0.2, L=3.0, mu0=10.0, sigma=1.0)
        self.assertTrue(any(i >= 30 for i in res2.violations))
        # lam = 1 -> chart of raw values
        res3 = ewma_chart(x, lam=1.0, L=3.0, mu0=10.0, sigma=1.0)
        np.testing.assert_allclose(res3.extra["series"], x)
        with self.assertRaises(ValueError):
            ewma_chart(x, lam=0.0)
        with self.assertRaises(ValueError):
            ewma_chart(x, lam=1.5)
        with self.assertRaises(ValueError):
            ewma_chart(x, L=-1.0)
        with self.assertRaises(ValueError):
            ewma_chart([1.0, 2.0], sigma=0.0)
        with self.assertRaises(ValueError):
            ewma_chart([1.0])
        with self.assertRaises(ValueError):
            ewma_chart([1.0, np.nan])

    def test_cusum(self):
        rng = np.random.default_rng(4)
        x = rng.normal(10.0, 1.0, size=50)
        res = cusum_chart(x, target=10.0, sigma=1.0, k=0.5, h=4.0)
        self.assertFalse(res.signal)
        shifted = np.r_[x, np.full(12, 11.5)]
        res2 = cusum_chart(shifted, target=10.0, sigma=1.0, k=0.5, h=4.0)
        self.assertTrue(res2.signal)
        self.assertTrue(any(i >= 50 for i in res2.signal_indices))
        self.assertGreater(res2.cplus.max(), 4.0 - 1e-9)
        self.assertIn("CUSUM", res2.summary())
        with self.assertRaises(ValueError):
            cusum_chart(x, k=0.0)
        with self.assertRaises(ValueError):
            cusum_chart(x, h=-1.0)
        with self.assertRaises(ValueError):
            cusum_chart([1.0])
        with self.assertRaises(ValueError):
            cusum_chart(x, sigma=0.0)

    def test_nelson_rules(self):
        # rule 1: one point beyond 3 sigma
        x = np.r_[np.zeros(10), [4.0]]
        rules = nelson_rules(x, center=0.0, sigma=1.0)
        self.assertTrue(any(r["rule"] == 1 and r["index"] == 10 for r in rules))
        # rule 2: 9 points on the same side
        rng = np.random.default_rng(5)
        base = rng.choice([-1.0, 1.0], size=12) * rng.uniform(0.1, 1.5, size=12)
        base[3:12] = np.abs(base[3:12]) + 0.1  # 9 positives in a row
        r2 = nelson_rules(base, center=0.0, sigma=1.0)
        self.assertTrue(any(r["rule"] == 2 and r["index"] == 11 for r in r2))
        self.assertFalse(any(r["rule"] == 1 for r in r2))
        # rule 3: 6 points strictly increasing
        inc = np.array([-2.6, -2.4, -2.2, -2.0, -1.8, -1.6])
        r3 = nelson_rules(inc, center=0.0, sigma=1.0)
        self.assertTrue(any(r["rule"] == 3 and r["index"] == 5 and r["direction"] == 1 for r in r3))
        self.assertFalse(any(r["rule"] == 1 for r in r3))
        # rule 4: 14 alternating points around the centre
        alt = np.array([0.5 if i % 2 == 0 else -0.5 for i in range(14)])
        r4 = nelson_rules(alt, center=0.0, sigma=1.0)
        self.assertTrue(any(r["rule"] == 4 and r["index"] >= 13 for r in r4))
        # rule 5: 2 of 3 beyond 2 sigma; rule 6: 4 of 5 beyond 1 sigma
        r5 = nelson_rules(np.array([2.5, 0.0, 2.3]), center=0.0, sigma=1.0)
        self.assertTrue(any(r["rule"] == 5 and r["index"] == 2 for r in r5))
        r6 = nelson_rules(np.array([1.2, 1.3, 0.0, 1.4, 1.1]), center=0.0, sigma=1.0)
        self.assertTrue(any(r["rule"] == 6 and r["index"] == 4 for r in r6))
        self.assertEqual(nelson_rules([0.1, -0.1, 0.2]), [])
        with self.assertRaises(ValueError):
            nelson_rules([1.0])
        with self.assertRaises(ValueError):
            nelson_rules(np.arange(10.0), sigma=0.0)


class TestCapability(unittest.TestCase):
    def test_centered_and_shifted(self):
        rng = np.random.default_rng(6)
        x = rng.normal(10.0, 1.0, size=2000)
        cap = process_capability(x, lsl=7.0, usl=13.0)
        self.assertAlmostEqual(cap.mean, x.mean())
        self.assertAlmostEqual(cap.cp, 6.0 / (6.0 * cap.sigma_within))
        self.assertAlmostEqual(cap.cpk, min(13 - cap.mean, cap.mean - 7) / (3 * cap.sigma_within))
        self.assertAlmostEqual(cap.pp, 6.0 / (6.0 * cap.sigma_overall))
        self.assertLess(abs(cap.cp - cap.cpk), 0.15)
        self.assertAlmostEqual(cap.sigma_overall, float(np.std(x, ddof=1)))
        shifted = process_capability(x + 1.0, lsl=7.0, usl=13.0)
        self.assertLess(shifted.cpk, shifted.cp)
        self.assertAlmostEqual(shifted.cpk, min(13 - shifted.mean, shifted.mean - 7) / (3 * shifted.sigma_within))
        self.assertIn("Process capability", cap.summary())

    def test_explicit_sigma_and_subgroups(self):
        x = np.arange(1.0, 11.0)
        cap = process_capability(x, lsl=0.0, usl=12.0, sigma_within=1.0)
        self.assertAlmostEqual(cap.cp, 2.0)
        self.assertAlmostEqual(cap.cpk, min(12 - 5.5, 5.5 - 0) / 3.0)
        rng = np.random.default_rng(7)
        X = rng.normal(50.0, 2.0, size=(20, 4))
        sub = process_capability(X, lsl=40.0, usl=60.0)
        self.assertAlmostEqual(sub.sigma_within, float((X.max(axis=1) - X.min(axis=1)).mean() / 2.059))
        self.assertAlmostEqual(sub.mean, float(X.mean()))
        self.assertGreater(sub.cp, 1.0)

    def test_validation(self):
        x = np.arange(10.0)
        with self.assertRaises(ValueError):
            process_capability(x, 10.0, 5.0)
        with self.assertRaises(ValueError):
            process_capability([1.0, 2.0], 0.0, 3.0)
        with self.assertRaises(ValueError):
            process_capability(np.ones((5, 1)), 0.0, 3.0)
        with self.assertRaises(ValueError):
            process_capability(np.ones(10), 0.0, 3.0)
        with self.assertRaises(ValueError):
            process_capability(x, 0.0, 10.0, sigma_within=0.0)
        with self.assertRaises(ValueError):
            process_capability(np.ones((5, 11)), 0.0, 3.0)
        with self.assertRaises(ValueError):
            process_capability(np.ones((2, 2, 2)), 0.0, 3.0)


if __name__ == "__main__":
    unittest.main()
