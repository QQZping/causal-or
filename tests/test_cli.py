import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from causal_or.cli import ESTIMATE_METHODS, build_parser, main


def run_cli(argv):
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(io.StringIO()):
        code = main(argv)
    return code, buf.getvalue()


class TestCLIInfo(unittest.TestCase):
    def test_info(self):
        code, out = run_cli(["info"])
        self.assertEqual(code, 0)
        self.assertIn("causal-or", out)
        self.assertIn("Estimators:", out)
        self.assertIn("factory_energy", out)
        self.assertIn("prescriptive", out)

    def test_unknown_command_exits(self):
        with self.assertRaises(SystemExit):
            run_cli(["nonsense"])
        with self.assertRaises(SystemExit):
            run_cli(["estimate", "--method", "bogus"])

    def test_parser_lists_methods(self):
        parser = build_parser()
        args = parser.parse_args(["estimate", "--method", "x_learner"])
        self.assertEqual(args.method, "x_learner")
        self.assertIn("aipw_crossfit", ESTIMATE_METHODS)


class TestCLIEstimate(unittest.TestCase):
    def test_aipw(self):
        code, out = run_cli(["estimate", "--dataset", "factory_energy", "--method", "aipw", "--n", "1200"])
        self.assertEqual(code, 0)
        self.assertIn("ATE (aipw)", out)
        self.assertIn("truth ATE", out)
        self.assertIn("|error|", out)

    def test_every_method_runs(self):
        for method in ESTIMATE_METHODS:
            code, out = run_cli(["estimate", "--dataset", "maintenance_uplift", "--method", method, "--n", "700"])
            self.assertEqual(code, 0, method)
            self.assertIn("truth ATE", out, method)

    def test_json_output(self):
        code, out = run_cli(["estimate", "--dataset", "factory_energy", "--method", "naive", "--n", "500", "--json"])
        payload = json.loads(out[out.index("{"):])
        self.assertEqual(payload["estimand"], "ATE")
        self.assertEqual(payload["method"], "difference-in-means")

    def test_refutation_battery(self):
        code, out = run_cli(["estimate", "--dataset", "factory_energy", "--method", "aipw",
                             "--n", "900", "--refute", "--refute-perm", "5", "--refute-rep", "3"])
        self.assertEqual(code, 0)
        self.assertIn("Refutation report", out)
        self.assertIn("checks passed", out)
        self.assertIn("placebo_treatment", out)


class TestCLIOptimize(unittest.TestCase):
    def test_eoq(self):
        code, out = run_cli(["optimize", "--problem", "eoq", "--demand", "10000", "--order-cost", "50", "--holding-cost", "2"])
        self.assertEqual(code, 0)
        self.assertIn("EOQ = 707.1068", out)

    def test_newsvendor(self):
        code, out = run_cli(["optimize", "--problem", "newsvendor"])
        self.assertEqual(code, 0)
        self.assertIn("critical fractile = 0.7273", out)
        self.assertIn("optimal order quantity", out)

    def test_knapsack(self):
        code, out = run_cli(["optimize", "--problem", "knapsack", "--items", "10", "--capacity", "30", "--seed", "1"])
        self.assertEqual(code, 0)
        self.assertIn("knapsack: items=10, capacity=30", out)
        self.assertIn("optimal value", out)
        self.assertIn("selected items", out)

    def test_pricing_both(self):
        code, out = run_cli(["optimize", "--problem", "pricing", "--method", "both", "--n", "3000"])
        self.assertEqual(code, 0)
        self.assertIn("OLS without instrument", out)
        self.assertIn("Optimal price (linear-demand-iv-2sls)", out)
        self.assertIn("truth price coefficient", out)

    def test_pricing_ols_only(self):
        code, out = run_cli(["optimize", "--problem", "pricing", "--method", "ols", "--n", "1500"])
        self.assertEqual(code, 0)
        self.assertIn("linear-demand-ols", out)

    def test_maintenance(self):
        code, out = run_cli(["optimize", "--problem", "maintenance", "--n", "1000", "--periods", "4", "--budget", "40"])
        self.assertEqual(code, 0)
        self.assertIn("MaintenanceSchedule", out)
        self.assertIn("lift vs random", out)


class TestCLISchedule(unittest.TestCase):
    def test_sa_ft06(self):
        code, out = run_cli(["schedule", "--instance", "ft06", "--iters", "800", "--seed", "0", "--flowshop"])
        self.assertEqual(code, 0)
        self.assertIn("simulated annealing: makespan", out)
        self.assertIn("FT06 best known = 55", out)
        self.assertIn("NEH on random 8x4 flow shop", out)

    def test_giffler_thompson(self):
        code, out = run_cli(["schedule", "--instance", "ft06", "--method", "gt", "--rule", "spt"])
        self.assertEqual(code, 0)
        self.assertIn("Giffler-Thompson (spt): makespan", out)

    def test_random_instance(self):
        code, out = run_cli(["schedule", "--instance", "random", "--iters", "200", "--seed", "3"])
        self.assertEqual(code, 0)
        self.assertIn("makespan", out)


class TestCLIBenchmarkAndDemo(unittest.TestCase):
    def test_benchmark_or_suite_with_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run_cli(["benchmark", "--suite", "or", "--out", tmp, "--seed", "0"])
            self.assertEqual(code, 0)
            self.assertIn("simplex-lp", out)
            self.assertIn("written", out)
            payload = json.loads((Path(tmp) / "or.json").read_text(encoding="utf-8"))
            self.assertIn("rows", payload)

    def test_benchmark_all_writes_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = str(Path(tmp) / "results")
            md = str(Path(tmp) / "REPORT.md")
            code, out = run_cli(["benchmark", "--suite", "all", "--out", out_dir, "--markdown", md, "--seed", "0"])
            self.assertEqual(code, 0)
            self.assertIn("ran all benchmark suites", out)
            self.assertTrue(Path(md).exists())
            self.assertTrue((Path(out_dir) / "causal.json").exists())

    def test_demo(self):
        code, out = run_cli(["demo", "--seed", "0"])
        self.assertEqual(code, 0)
        self.assertIn("causal-or demo", out)
        self.assertIn("Causal effect of high set-point", out)
        self.assertIn("Maintenance targeting", out)


if __name__ == "__main__":
    unittest.main()
