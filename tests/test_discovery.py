import unittest

import numpy as np

from causal_or.causal import (
    CausalGraph,
    partial_correlation,
    pc_algorithm,
    structural_hamming_distance,
)


def _sem_data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = 0.8 * x0 + rng.normal(size=n)
    x2 = 0.6 * x0 + rng.normal(size=n)
    x3 = 0.7 * x1 + 0.5 * x2 + rng.normal(size=n)
    x4 = 0.9 * x3 + rng.normal(size=n)
    return np.column_stack([x0, x1, x2, x3, x4])


class TestPartialCorrelation(unittest.TestCase):
    def test_basic_properties(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=2000)
        y = rng.normal(size=2000)
        r, p = partial_correlation(x, y)
        self.assertLess(abs(r), 0.06)
        self.assertGreater(p, 0.05)
        r, p = partial_correlation(x, 3.0 * x + rng.normal(scale=0.1, size=2000))
        self.assertGreater(r, 0.95)
        self.assertLess(p, 1e-10)
        r, p = partial_correlation(x, rng.normal(size=2000), Z=x)
        self.assertAlmostEqual(r, 0.0, places=6)
        self.assertAlmostEqual(p, 1.0, places=6)

    def test_confounding_removed_by_conditioning(self):
        rng = np.random.default_rng(2)
        z = rng.normal(size=3000)
        a = 0.7 * z + rng.normal(size=3000)
        b = -0.5 * z + rng.normal(size=3000)
        r_marg, p_marg = partial_correlation(a, b)
        self.assertLess(p_marg, 0.001)
        r_cond, p_cond = partial_correlation(a, b, Z=z.reshape(-1, 1))
        self.assertLess(abs(r_cond), 0.05)
        self.assertGreater(p_cond, 0.05)

    def test_validation(self):
        with self.assertRaises(ValueError):
            partial_correlation([1, 2, 3], [1, 2, 3])
        with self.assertRaises(ValueError):
            partial_correlation(np.arange(10.0), np.arange(9.0))
        with self.assertRaises(ValueError):
            partial_correlation(np.arange(10.0), np.arange(10.0), Z=np.ones((9, 1)))
        with self.assertRaises(ValueError):
            partial_correlation(np.arange(6.0), np.arange(6.0), Z=np.ones((6, 4)))


class TestPC(unittest.TestCase):
    def test_recovers_skeleton_and_v_structure(self):
        data = _sem_data(n=4000, seed=3)
        names = ["x0", "x1", "x2", "x3", "x4"]
        g = pc_algorithm(data, alpha=0.01, max_cond_size=2, columns=names)
        expected = {
            frozenset(("x0", "x1")), frozenset(("x0", "x2")), frozenset(("x1", "x3")),
            frozenset(("x2", "x3")), frozenset(("x3", "x4")),
        }
        self.assertEqual(g.skeleton, expected)
        # collider at x3: x1 -> x3 <- x2
        self.assertTrue(g.is_directed("x1", "x3"))
        self.assertTrue(g.is_directed("x2", "x3"))
        self.assertFalse(g.is_directed("x3", "x1"))
        self.assertTrue(g.is_adjacent("x1", "x3"))
        self.assertFalse(g.is_adjacent("x1", "x2"))
        self.assertEqual(g.neighbors("x3"), {"x1", "x2", "x4"})
        # Meek R1 further orients x3 -> x4 (x1 -> x3, x4 not adjacent to x1)
        self.assertTrue(g.is_directed("x3", "x4"))
        self.assertFalse(g.is_directed("x4", "x3"))
        self.assertEqual(sorted(g.undirected_edges()),
                         [("x0", "x1"), ("x0", "x2")])
        self.assertEqual(g.edge_list()[0][2], "-->")
        self.assertIn("CausalGraph", g.summary())
        self.assertEqual(len(g.nodes), 5)

    def test_shd_against_truth(self):
        data = _sem_data(n=5000, seed=4)
        names = ["x0", "x1", "x2", "x3", "x4"]
        g = pc_algorithm(data, alpha=0.01, max_cond_size=2, columns=names)
        truth = [("x0", "x1"), ("x0", "x2"), ("x1", "x3"), ("x2", "x3"), ("x3", "x4")]
        shd = structural_hamming_distance(truth, g)
        self.assertEqual(shd["missing"], 0)
        self.assertEqual(shd["extra"], 0)
        self.assertEqual(shd["reversed"], 0)
        # x0-x1 and x0-x2 remain undirected (Markov equivalence); Meek R1 orients x3->x4
        self.assertEqual(shd["undirected_truth_edges"], 2)
        self.assertEqual(shd["shd"], 2)
        # perfect directed graph gives zero distance
        perfect = CausalGraph(nodes=names, skeleton={frozenset(e) for e in truth},
                              directed={("x0", "x1"), ("x0", "x2"), ("x1", "x3"), ("x2", "x3"), ("x3", "x4")})
        self.assertEqual(structural_hamming_distance(truth, perfect)["shd"], 0)

    def test_independent_variables_have_no_edges(self):
        rng = np.random.default_rng(5)
        data = rng.normal(size=(1500, 4))
        g = pc_algorithm(data, alpha=0.01, max_cond_size=1)
        self.assertEqual(g.skeleton, set())
        self.assertEqual(g.directed, set())
        self.assertEqual(g.neighbors("x0"), set())

    def test_chain_orientation_via_meek_r1(self):
        # x0 -> x1 -> x2 plus x0 -> x2 would create a triangle; use chain x0 - x1 - x2
        # with collider x0 -> x1 <- x2; Meek R1 then must orient x1 -> x2? build a graph where
        # v-structure + R1 forces an extra orientation: x0 -> x1 <- x2, x1 -> x3, x2 - x3
        rng = np.random.default_rng(6)
        n = 5000
        x0 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        x1 = 0.8 * x0 + 0.8 * x2 + rng.normal(size=n)       # collider x1
        x3 = 0.9 * x1 + rng.normal(size=n)
        data = np.column_stack([x0, x1, x2, x3])
        g = pc_algorithm(data, alpha=0.01, max_cond_size=2)
        self.assertTrue(g.is_directed("x0", "x1"))
        self.assertTrue(g.is_directed("x2", "x1"))
        self.assertTrue(g.is_directed("x1", "x3"))

    def test_validation_and_networkx_export(self):
        with self.assertRaises(ValueError):
            pc_algorithm(np.ones((5, 3)))
        with self.assertRaises(ValueError):
            pc_algorithm(np.ones((20, 2)), max_cond_size=-1)
        with self.assertRaises(ValueError):
            pc_algorithm(np.ones((20, 3)), columns=["a", "b"])
        g = pc_algorithm(_sem_data(n=2000, seed=7), alpha=0.01, max_cond_size=1)
        nxg = g.to_networkx()
        self.assertEqual(nxg.number_of_nodes(), 5)
        self.assertGreater(nxg.number_of_edges(), 0)
        with self.assertRaises(ValueError):
            pc_algorithm(_sem_data(n=0))


if __name__ == "__main__":
    unittest.main()
