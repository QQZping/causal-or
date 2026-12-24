import itertools
import unittest

import numpy as np

from causal_or.ops.scheduling import (
    FT06,
    FT06_OPTIMUM,
    completion_times,
    decode_job_sequence,
    edd,
    flowshop_lower_bound,
    flowshop_makespan,
    giffler_thompson,
    job_shop_makespan,
    johnson,
    list_to_base,
    lpt,
    moore_hodgson,
    neh,
    random_job_shop_instance,
    simulated_annealing_job_shop,
    single_machine_metrics,
    spt,
    validate_job_shop,
    wspt,
)


class TestSingleMachine(unittest.TestCase):
    def test_spt_minimises_mean_completion(self):
        p = [3, 1, 4, 1, 5, 9, 2, 6]
        order = spt(p)
        self.assertEqual(order[0], 1)  # shortest job first (ties by index)
        # brute force on a smaller instance to confirm optimality of SPT
        p_small = [4, 2, 7, 1]
        brute = min(sum(completion_times(list(perm), p_small)) for perm in itertools.permutations(range(4)))
        self.assertAlmostEqual(sum(completion_times(spt(p_small), p_small)), brute)
        self.assertAlmostEqual(sum(completion_times(order, p)), single_machine_metrics(order, p)["total_completion"])

    def test_wspt_is_smiths_rule(self):
        p = [10, 2, 5]
        w = [1, 1, 1]
        self.assertEqual(wspt(p, w), [1, 2, 0])
        p2 = [3, 4]
        w2 = [3, 2]  # ratios 1 and 2 -> job 0 first
        self.assertEqual(wspt(p2, w2), [0, 1])

    def test_edd_minimises_lmax(self):
        rng = np.random.default_rng(0)
        for _ in range(6):
            p = rng.integers(1, 10, 5).astype(float)
            d = rng.integers(1, 30, 5).astype(float)
            order = edd(d)
            lmax = single_machine_metrics(order, p, d)["lmax"]
            brute = min(single_machine_metrics(list(perm), p, d)["lmax"] for perm in itertools.permutations(range(5)))
            self.assertAlmostEqual(lmax, brute)

    def test_moore_hodgson(self):
        p = [3, 4, 2, 6, 1]
        d = [4, 6, 8, 10, 12]
        order, n_tardy, tardy = moore_hodgson(p, d)
        # brute force minimum number of tardy jobs
        best = 10**9
        for perm in itertools.permutations(range(5)):
            C = completion_times(list(perm), p)
            best = min(best, int(np.sum(C > d)))
        self.assertEqual(n_tardy, best)
        self.assertEqual(len(tardy), n_tardy)
        self.assertEqual(sorted(order), list(range(5)))
        # all jobs on time when due dates are loose
        order2, nt2, _ = moore_hodgson([1, 1, 1], [10, 10, 10])
        self.assertEqual(nt2, 0)
        self.assertEqual(order2, [0, 1, 2])
        with self.assertRaises(ValueError):
            moore_hodgson([1, 2], [1])

    def test_weights_and_metrics(self):
        p = [2, 3, 4]
        w = [1, 2, 3]
        m = single_machine_metrics([0, 1, 2], p, d=[2, 5, 9], w=w)
        self.assertAlmostEqual(m["makespan"], 9.0)
        self.assertAlmostEqual(m["total_weighted_completion"], 1 * 2 + 2 * 5 + 3 * 9)
        self.assertEqual(m["n_tardy"], 0.0)

    def test_lpt(self):
        p = [5, 5, 4, 4, 3, 3, 2, 2]
        assign, ms = lpt(p, 2)
        self.assertEqual(sorted(j for a in assign for j in a), list(range(8)))
        self.assertGreaterEqual(ms, sum(p) / 2)
        self.assertLessEqual(ms, sum(p) / 2 + max(p))
        with self.assertRaises(ValueError):
            lpt([1, 2], 0)


class TestFlowShop(unittest.TestCase):
    def test_makespan_by_hand(self):
        T = np.array([[2, 3], [4, 1], [3, 2]])
        ms, C = flowshop_makespan([0, 1, 2], T)
        # machine 1: 2, 6, 9 ; machine 2: 5, 7, 11 (wait: job1 m2 starts max(6,5)=6 ->7; job2 m2 starts max(9,7)=9 ->11)
        self.assertAlmostEqual(ms, 11.0)
        np.testing.assert_allclose(C[:, 0], [2, 6, 9])
        np.testing.assert_allclose(C[:, 1], [5, 7, 11])

    def test_johnson_is_optimal(self):
        rng = np.random.default_rng(1)
        for _ in range(10):
            T = rng.integers(1, 10, (5, 2)).astype(float)
            order = johnson(T)
            got, _ = flowshop_makespan(order, T)
            best = min(flowshop_makespan(list(p), T)[0] for p in itertools.permutations(range(5)))
            self.assertAlmostEqual(got, best)
        with self.assertRaises(ValueError):
            johnson(np.ones((3, 3)))

    def test_neh_beats_or_equals_edd_like_orders(self):
        rng = np.random.default_rng(2)
        T = rng.integers(1, 20, (8, 4)).astype(float)
        seq, ms = neh(T)
        self.assertEqual(sorted(seq), list(range(8)))
        self.assertAlmostEqual(ms, flowshop_makespan(seq, T)[0])
        # NEH never loses to simply appending jobs in decreasing total-work order
        desc = [int(j) for j in np.argsort(-T.sum(axis=1), kind="stable")]
        self.assertLessEqual(ms, flowshop_makespan(desc, T)[0])
        self.assertLessEqual(flowshop_lower_bound(T), ms + 1e-9)

    def test_invalid_permutation(self):
        T = np.ones((3, 2))
        with self.assertRaises(ValueError):
            flowshop_makespan([0, 0, 1], T)
        with self.assertRaises(ValueError):
            flowshop_makespan([0, 1, 2], np.ones(3))


class TestJobShop(unittest.TestCase):
    def test_ft06_instance_is_valid_and_base_feasible(self):
        validate_job_shop(FT06)
        seq = list_to_base(FT06)
        ms, starts = decode_job_sequence(FT06, seq)
        self.assertGreater(ms, FT06_OPTIMUM)
        self.assertEqual(len(starts), 36)
        # machine non-overlap check
        for m in range(6):
            intervals = []
            for (j, k), st in starts.items():
                mm, dur = FT06[j][k]
                if mm == m:
                    intervals.append((st, st + dur))
            intervals.sort()
            for (s1, e1), (s2, e2) in zip(intervals, intervals[1:]):
                self.assertLessEqual(e1, s2 + 1e-9)

    def test_decode_rejects_bad_sequences(self):
        with self.assertRaises(ValueError):
            decode_job_sequence(FT06, list_to_base(FT06)[:-1])
        with self.assertRaises(ValueError):
            decode_job_sequence(FT06, [99] * 36)
        with self.assertRaises(ValueError):
            validate_job_shop([[(0, 1), (0, 2)]])
        with self.assertRaises(ValueError):
            validate_job_shop([[(0, -1)]])

    def test_giffler_thompson_produces_feasible_schedules(self):
        res = giffler_thompson(FT06, rule="mwkr")
        self.assertEqual(sorted(res.sequence), sorted(list_to_base(FT06)))
        self.assertAlmostEqual(res.makespan, job_shop_makespan(FT06, res.sequence))
        for rule in ("spt", "lpt", "fcfs"):
            r = giffler_thompson(FT06, rule=rule)
            self.assertGreaterEqual(r.makespan, FT06_OPTIMUM)

    def test_simulated_annealing_improves_and_finds_good_solution(self):
        res = simulated_annealing_job_shop(FT06, n_iter=3000, seed=7)
        self.assertAlmostEqual(res.makespan, job_shop_makespan(FT06, res.sequence))
        self.assertGreaterEqual(res.makespan, FT06_OPTIMUM)
        self.assertLessEqual(res.makespan, 62)
        self.assertEqual(res.history[-1], res.makespan)
        self.assertEqual(res.iterations, 3000)
        # history is monotonically improving
        self.assertTrue(all(b <= a for a, b in zip(res.history, res.history[1:])))

    def test_random_instance_and_trivial_restart(self):
        inst = random_job_shop_instance(4, 3, seed=1)
        self.assertEqual(len(inst), 4)
        for job in inst:
            self.assertEqual(sorted(m for m, _ in job), [0, 1, 2])
        res = simulated_annealing_job_shop(inst, n_iter=500, seed=2)
        self.assertGreater(res.makespan, 0)
        single = [[(0, 5)]]
        r = simulated_annealing_job_shop(single, n_iter=10, seed=0)
        self.assertEqual(r.makespan, 5.0)
        self.assertEqual(r.iterations, 0)


if __name__ == "__main__":
    unittest.main()
