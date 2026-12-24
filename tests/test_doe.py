import unittest

import numpy as np

from causal_or.ops import (
    alias_structure,
    analyze_factorial,
    central_composite_design,
    fractional_factorial,
    full_factorial,
    response_surface,
)


class TestFactorial(unittest.TestCase):
    def test_full_factorial_structure(self):
        d = full_factorial(3)
        self.assertEqual(d.matrix.shape, (8, 3))
        self.assertEqual(d.factors, ["x1", "x2", "x3"])
        self.assertTrue(set(np.unique(d.matrix).tolist()) == {-1.0, 1.0})
        np.testing.assert_allclose(d.matrix.T @ d.matrix, 8.0 * np.eye(3))
        np.testing.assert_allclose(d.matrix.sum(axis=0), 0.0)
        self.assertTrue(d.as_dataframe().shape == (8, 3))
        self.assertIn("full_factorial", d.summary())
        named = full_factorial(["temp", "pressure"])
        self.assertEqual(named.factors, ["temp", "pressure"])
        self.assertEqual(named.matrix.shape, (4, 2))
        with self.assertRaises(ValueError):
            full_factorial(0)
        with self.assertRaises(ValueError):
            full_factorial(["a", "a"])
        with self.assertRaises(ValueError):
            full_factorial(13)

    def test_randomisation_reproducible(self):
        a = full_factorial(2, randomize=True, seed=5)
        b = full_factorial(2, randomize=True, seed=5)
        c = full_factorial(2, randomize=True, seed=6)
        np.testing.assert_allclose(a.matrix, b.matrix)
        self.assertFalse(np.allclose(a.matrix, c.matrix) and np.allclose(a.matrix, full_factorial(2).matrix))

    def test_analyze_factorial(self):
        d = full_factorial(3)
        M = d.matrix
        rng = np.random.default_rng(0)
        y = 10.0 + 3.0 * M[:, 0] - 2.0 * M[:, 1] + 1.5 * M[:, 0] * M[:, 1] + rng.normal(scale=0.05, size=8)
        res = analyze_factorial(d, y)
        names = res.names
        self.assertIn("intercept", names)
        self.assertIn("x1*x2", names)
        coef = dict(zip(names, res.coef))
        self.assertAlmostEqual(coef["intercept"], 10.0, delta=0.06)
        self.assertAlmostEqual(coef["x1"], 3.0, delta=0.06)
        self.assertAlmostEqual(coef["x2"], -2.0, delta=0.06)
        self.assertAlmostEqual(coef["x1*x2"], 1.5, delta=0.06)
        self.assertAlmostEqual(coef["x3"], 0.0, delta=0.06)
        effects = dict(zip(names, res.effects))
        self.assertAlmostEqual(effects["x1"], 6.0, delta=0.12)  # effect = 2 * coded coefficient
        self.assertTrue(np.isnan(effects["intercept"]))
        self.assertEqual(set(res.active_terms(alpha=0.01)), {"x1", "x2", "x1*x2"})
        self.assertGreater(res.r2, 0.99)
        self.assertEqual(res.df_resid, 8 - 7)
        self.assertIn("two-level factorial", res.summary())
        # main-effects-only model
        res_main = analyze_factorial(d, y, interactions=False)
        self.assertEqual(res_main.names, ["intercept", "x1", "x2", "x3"])
        self.assertEqual(res_main.df_resid, 4)

    def test_analyze_validation(self):
        d = full_factorial(2)
        y = np.arange(4.0)
        with self.assertRaises(ValueError):
            analyze_factorial(d, y[:-1])
        with self.assertRaises(ValueError):
            analyze_factorial(d, np.r_[y[:3], np.nan])
        with self.assertRaises(ValueError):
            analyze_factorial(full_factorial(3), y[:4])  # too few runs? 4 vs 8 mismatch
        # 4 runs cannot estimate the 6 parameters of the full quadratic model
        with self.assertRaises(ValueError):
            response_surface(full_factorial(2), np.ones(4))


class TestFractional(unittest.TestCase):
    def test_half_fraction_resolution_v(self):
        d = fractional_factorial(["A", "B", "C", "D"], ["ABCDE"])
        self.assertEqual(d.matrix.shape, (16, 5))
        self.assertEqual(d.factors, ["A", "B", "C", "D", "E"])
        self.assertEqual(d.meta["resolution"], 5)
        self.assertEqual(d.meta["defining_relation"], ["I = ABCDE"])
        cols = {f: d.matrix[:, j] for j, f in enumerate(d.factors)}
        np.testing.assert_allclose(cols["E"], cols["A"] * cols["B"] * cols["C"] * cols["D"])
        # main effects are mutually orthogonal
        Dm = d.matrix
        np.testing.assert_allclose(Dm.T @ Dm, 16.0 * np.eye(5))
        aliases = alias_structure(d)
        self.assertEqual(aliases["A"], ["BCDE"])
        self.assertEqual(aliases["E"], ["ABCD"])
        self.assertEqual(len(aliases["C"][0]), 4)
        self.assertEqual(set(aliases), set(d.factors))
        self.assertIn("fractional_factorial", d.summary())

    def test_resolution_iii_fraction(self):
        d = fractional_factorial(["A", "B"], ["ABC"])
        self.assertEqual(d.matrix.shape, (4, 3))
        self.assertEqual(d.meta["resolution"], 3)
        cols = {f: d.matrix[:, j] for j, f in enumerate(d.factors)}
        np.testing.assert_allclose(cols["C"], cols["A"] * cols["B"])
        aliases = alias_structure(d)
        self.assertEqual(aliases["A"], ["BC"])
        self.assertEqual(aliases["C"], ["AB"])

    def test_multiple_generators(self):
        d = fractional_factorial(["A", "B", "C"], ["ABD", "ACE"])
        self.assertEqual(d.matrix.shape, (8, 5))
        self.assertEqual(d.meta["resolution"], 3)  # ABD, ACE length 3, BCDE length 4
        cols = {f: d.matrix[:, j] for j, f in enumerate(d.factors)}
        np.testing.assert_allclose(cols["D"], cols["A"] * cols["B"])
        np.testing.assert_allclose(cols["E"], cols["A"] * cols["C"])
        # A * ABD = BD and A * ACE = CE
        self.assertEqual(alias_structure(d)["A"], ["BD", "CE"])
        self.assertEqual(alias_structure(d)["D"], ["AB", "BCE"])
        random_design = fractional_factorial(["A", "B", "C", "D"], ["ABCDE"], randomize=True, seed=3)
        same = fractional_factorial(["A", "B", "C", "D"], ["ABCDE"], randomize=True, seed=3)
        np.testing.assert_allclose(random_design.matrix, same.matrix)

    def test_fractional_validation(self):
        with self.assertRaises(ValueError):
            fractional_factorial(["A", "B"], [])
        with self.assertRaises(ValueError):
            fractional_factorial(["A", "B"], ["ABCD"])  # two new letters at once
        with self.assertRaises(ValueError):
            fractional_factorial(["a", "b"], ["abc"])  # lowercase base names rejected
        with self.assertRaises(ValueError):
            fractional_factorial(["A", "B"], ["AAB"])
        with self.assertRaises(ValueError):
            fractional_factorial(["A", "B"], ["AB1"])
        # a letter already used as a new factor cannot be introduced twice
        with self.assertRaises(ValueError):
            fractional_factorial(["A", "B"], ["ABC", "ABC"])
        # introducing a third new letter after C is fine: Z = A*B (valid resolution III design)
        ok = fractional_factorial(["A", "B"], ["ABZ"])
        self.assertEqual(ok.factors, ["A", "B", "Z"])
        self.assertEqual(ok.matrix.shape, (4, 3))
        # two generators each adding one factor: C = AB, D = AB... second word introduces D
        multi = fractional_factorial(["A", "B"], ["ABC", "ABD"])
        self.assertEqual(multi.matrix.shape, (4, 4))
        np.testing.assert_allclose(multi.matrix[:, 2], multi.matrix[:, 0] * multi.matrix[:, 1])
        np.testing.assert_allclose(multi.matrix[:, 3], multi.matrix[:, 0] * multi.matrix[:, 1])


class TestCCDAndRSM(unittest.TestCase):
    def test_ccd_structure(self):
        d = central_composite_design(2, alpha="rotatable", n_center=4)
        alpha = (2 ** 2) ** 0.25
        self.assertEqual(d.matrix.shape, (4 + 4 + 4, 2))
        self.assertAlmostEqual(d.meta["alpha"], alpha)
        self.assertAlmostEqual(alpha, 2 ** 0.5)
        self.assertEqual(d.meta["parts"].count("factorial"), 4)
        self.assertEqual(d.meta["parts"].count("axial"), 4)
        self.assertEqual(d.meta["parts"].count("center"), 4)
        axial = d.matrix[np.array(d.meta["parts"]) == "axial"]
        np.testing.assert_allclose(np.abs(axial).max(axis=1), alpha)
        np.testing.assert_allclose(np.abs(axial).sum(axis=1), alpha)
        face = central_composite_design(3, alpha="face", n_center=2)
        self.assertEqual(face.matrix.shape, (8 + 6 + 2, 3))
        self.assertAlmostEqual(face.meta["alpha"], 1.0)
        custom = central_composite_design(2, alpha=1.5, n_center=1)
        self.assertAlmostEqual(custom.meta["alpha"], 1.5)
        rand = central_composite_design(2, n_center=2, randomize=True, seed=1)
        self.assertEqual(len(rand.meta["parts"]), 10)

    def test_ccd_validation(self):
        with self.assertRaises(ValueError):
            central_composite_design(1)
        with self.assertRaises(ValueError):
            central_composite_design(9)
        with self.assertRaises(ValueError):
            central_composite_design(2, n_center=0)
        with self.assertRaises(ValueError):
            central_composite_design(2, alpha="magic")
        with self.assertRaises(ValueError):
            central_composite_design(2, alpha=-1.0)

    def test_response_surface_recovers_quadratic(self):
        rng = np.random.default_rng(1)
        d = central_composite_design(2, alpha="rotatable", n_center=4)
        M = d.matrix
        y = (5.0 + 2.0 * M[:, 0] - 1.0 * M[:, 1] + 0.5 * M[:, 0] * M[:, 1]
             - 1.5 * M[:, 0] ** 2 - 0.8 * M[:, 1] ** 2 + rng.normal(scale=0.05, size=M.shape[0]))
        res = response_surface(d, y)
        self.assertEqual(res.n, 12)
        self.assertEqual(res.df_resid, 12 - 6)
        coef = dict(zip(res.names, res.coef))
        self.assertAlmostEqual(coef["intercept"], 5.0, delta=0.1)
        self.assertAlmostEqual(coef["x1"], 2.0, delta=0.1)
        self.assertAlmostEqual(coef["x2"], -1.0, delta=0.1)
        self.assertAlmostEqual(coef["x1*x2"], 0.5, delta=0.1)
        self.assertAlmostEqual(coef["^2:x1"], -1.5, delta=0.1)
        self.assertAlmostEqual(coef["^2:x2"], -0.8, delta=0.1)
        self.assertIn("^2:x1", res.names)
        self.assertIn("response surface", res.summary())
        self.assertIsNone(res.effects)
        self.assertGreater(res.r2, 0.999)

    def test_rsm_validation(self):
        d = central_composite_design(2, alpha="face", n_center=2)  # 8 runs, 6 parameters
        with self.assertRaises(ValueError):
            response_surface(d, np.ones(3))
        with self.assertRaises(ValueError):
            response_surface(d, np.r_[np.ones(7), np.inf])
        small = full_factorial(2)  # 4 runs, 6 quadratic parameters
        with self.assertRaises(ValueError):
            response_surface(small, np.ones(4))


if __name__ == "__main__":
    unittest.main()
