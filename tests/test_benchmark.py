import json
import tempfile
import unittest
from pathlib import Path

from causal_or import __version__
from causal_or.eval import (
    benchmark_causal,
    benchmark_extended,
    benchmark_or,
    benchmark_prescriptive,
    estimator_registry,
    run_all_benchmarks,
    to_markdown,
)


class TestCausalBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = benchmark_causal(n_rep=2, n=900, seed=0, datasets=("factory_energy",))

    def test_structure(self):
        self.assertEqual(len(estimator_registry()), 8)
        rows = self.res["rows"]
        self.assertEqual(len(rows), 2 * len(estimator_registry()))
        for r in rows:
            for key in ("dataset", "estimator", "estimate", "truth", "error", "se", "ci_low", "ci_high", "runtime_ms"):
                self.assertIn(key, r)
        summary = self.res["summary"]
        self.assertEqual(len(summary), len(estimator_registry()))
        for row in summary:
            self.assertEqual(row["n_reps"], 2)
            self.assertEqual(row["dataset"], "factory_energy")
            self.assertGreaterEqual(row["coverage"], 0.0)
            self.assertLessEqual(row["coverage"], 1.0)

    def test_naive_is_biased_and_adjusted_methods_are_not(self):
        by = {r["estimator"]: r for r in self.res["summary"]}
        self.assertGreater(abs(by["naive"]["bias"]), 1.0)
        for name in ("ipw_hajek", "aipw", "aipw_crossfit", "regression_adjustment", "t_learner", "x_learner", "dml_plr"):
            self.assertLess(abs(by[name]["bias"]), abs(by["naive"]["bias"]), name)
            self.assertLess(by[name]["rmse"], by["naive"]["rmse"], name)

    def test_aggregate_helper(self):
        from causal_or.eval.benchmark import _aggregate

        rows = [
            {"g": "a", "estimate": 1.0, "truth": 0.0, "error": 1.0, "ci_low": 0.5, "ci_high": 1.5, "covered": True, "runtime_ms": 1.0},
            {"g": "a", "estimate": 3.0, "truth": 0.0, "error": 3.0, "ci_low": 2.5, "ci_high": 3.5, "covered": False, "runtime_ms": 3.0},
        ]
        out = _aggregate(rows, ["g"])
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]["bias"], 2.0)
        self.assertAlmostEqual(out[0]["rmse"], float((1 + 9) / 2) ** 0.5)
        self.assertAlmostEqual(out[0]["coverage"], 0.5)
        self.assertAlmostEqual(out[0]["mean_ci_width"], 1.0)
        self.assertAlmostEqual(out[0]["mean_runtime_ms"], 2.0)


class TestORBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = benchmark_or(seed=0)
        cls.by = {r["model"]: r for r in cls.res["rows"]}

    def test_checks_pass(self):
        self.assertLess(self.by["simplex-lp"]["value"], 1e-6)
        self.assertEqual(self.by["branch-and-bound-knapsack"]["value"], 0.0)
        self.assertEqual(self.by["johnson-2machine"]["value"], 0.0)
        self.assertLess(self.by["job-shop-sa(FT06)"]["gap"], 0.15)
        self.assertLess(self.by["weibull-mle(censored)"]["value"], 0.3)
        self.assertLess(self.by["flow-shop-NEH(10x5)"]["value"], 0.3)
        self.assertGreaterEqual(self.by["inventory-(s,S)-DP"]["value"], 0.0)
        self.assertLess(self.by["mmc-simulation(2,1.5,3)"]["value"], 0.08)
        self.assertLess(self.by["inventory-simulation"]["value"], 0.15)
        self.assertEqual(self.by["inventory-simulation"]["metric"], "rel_error_mean_cost_vs_stationary_DP")

    def test_every_row_is_json_serialisable(self):
        text = json.dumps(self.res)
        self.assertIn("simplex-lp", text)


class TestPrescriptiveBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = benchmark_prescriptive(seed=0)

    def test_rows(self):
        rows = self.res["rows"]
        policies = {(r["study"], r["policy"]) for r in rows}
        self.assertIn(("maintenance_targeting", "causal_x_learner"), policies)
        self.assertIn(("maintenance_targeting", "blanket"), policies)
        self.assertIn(("pricing", "iv_controls"), policies)
        self.assertIn(("allocation", "knapsack_dp_vs_greedy"), policies)

    def test_causal_targeting_beats_blanket(self):
        rows = self.res["rows"]
        causal = [r for r in rows if r["study"] == "maintenance_targeting" and r["policy"].startswith("causal_")]
        blanket = [r for r in rows if r["study"] == "maintenance_targeting" and r["policy"] == "blanket"]
        self.assertTrue(causal)
        for c in causal:
            self.assertGreater(c["lift_vs_random"], 1.0)
            self.assertLess(c["pehe"], 0.5)
            self.assertGreater(c["qini"], 0.0)
            for b in blanket:
                self.assertGreater(c["benefit"], 1.5 * b["benefit"])

    def test_iv_pricing_is_near_optimal(self):
        rows = {r["policy"]: r for r in self.res["rows"] if r["study"] == "pricing"}
        self.assertLess(abs(rows["iv_controls"]["price_error"]), 1.5)
        self.assertGreater(rows["iv_controls"]["profit_ratio"], 0.995)
        # OLS ignores endogeneity and lands further from the true optimum
        self.assertGreater(abs(rows["ols_no_controls"]["price_error"]), abs(rows["iv_controls"]["price_error"]))
        self.assertLess(rows["ols_no_controls"]["profit_ratio"], rows["iv_controls"]["profit_ratio"])

    def test_allocation(self):
        row = [r for r in self.res["rows"] if r["study"] == "allocation"][0]
        self.assertGreaterEqual(row["benefit"], row["greedy_benefit"] - 1e-9)


class TestRunAll(unittest.TestCase):
    def test_writes_files_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            report = Path(tmp) / "REPORT.md"
            res = run_all_benchmarks(out_dir=str(out), seed=0, write_markdown=str(report))
            self.assertEqual(res["meta"]["version"], __version__)
            self.assertGreater(res["meta"]["runtime_s"], 0.0)
            self.assertIn("timestamp", res["meta"])
            for name in ("causal.json", "or.json", "prescriptive.json", "extended.json", "summary.json"):
                p = out / name
                self.assertTrue(p.exists(), name)
                json.loads(p.read_text(encoding="utf-8"))
            text = report.read_text(encoding="utf-8")
            self.assertIn("# causal-or benchmark report", text)
            self.assertIn("## 1. Causal estimators", text)
            self.assertIn("| dataset | estimator |", text)
            self.assertIn("## 4. Extended studies", text)
            self.assertIn("forecast-backtest", text)
            self.assertEqual(len(res["extended"]["rows"]), 20)
            self.assertEqual(text, to_markdown(res))
            # seed reproducibility of metadata structure
            res2 = run_all_benchmarks(seed=0)
            self.assertEqual(res2["meta"]["seed"], 0)


class TestExtendedBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = benchmark_extended(seed=0)
        cls.by_study = {r["study"]: r for r in cls.res["rows"]}

    def test_all_checks_pass(self):
        rows = self.res["rows"]
        self.assertEqual(len(rows), 20)
        failed = [(r["study"], r["metric"], r["value"]) for r in rows if not r["passed"]]
        self.assertEqual(failed, [])
        self.assertEqual(len(self.by_study), 20)
        for r in rows:
            for key in ("domain", "study", "metric", "value", "reference", "gap", "passed"):
                self.assertIn(key, r)
            self.assertIsInstance(r["passed"], bool)

    def test_domains_and_studies(self):
        domains = {r["domain"] for r in self.res["rows"]}
        self.assertEqual(domains, {"causal-extended", "planning", "quality"})
        for study in ("cox-ph", "rmst-difference", "meta-analysis", "power-calibration", "mediation",
                      "gps-dose-response", "staggered-did", "forecast-backtest", "wagner-whitin-dp",
                      "mrp-netting", "bin-packing-exact", "cpm-crashing", "tsp-nn2opt", "vrp-clarke-wright",
                      "geometric-median", "mdp-value-vs-policy-iteration", "cusum-shift-detection",
                      "process-capability", "factorial-doe", "crow-amsaa-growth"):
            self.assertIn(study, self.by_study, study)

    def test_quantitative_quality(self):
        self.assertLess(self.by_study["cox-ph"]["value"], 0.1)
        self.assertLess(self.by_study["staggered-did"]["value"], 0.2)
        self.assertLess(self.by_study["forecast-backtest"]["value"], 0.92)
        self.assertLess(self.by_study["wagner-whitin-dp"]["value"], 1e-6)
        self.assertLess(self.by_study["mrp-netting"]["value"], 1e-6)
        self.assertLess(self.by_study["mdp-value-vs-policy-iteration"]["value"], 1e-6)
        self.assertLess(self.by_study["tsp-nn2opt"]["value"], 0.1)
        self.assertLess(self.by_study["crow-amsaa-growth"]["value"], 0.25)
        self.assertGreater(self.by_study["vrp-clarke-wright"]["value"], 0.3)
        self.assertLess(self.by_study["rmst-difference"]["value"], 1e-4)
        json.dumps(self.res)


if __name__ == "__main__":
    unittest.main()
