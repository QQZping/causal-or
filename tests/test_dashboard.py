import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from html.parser import HTMLParser
from pathlib import Path

from causal_or.eval import benchmark_causal, benchmark_or, benchmark_prescriptive
from causal_or.report.dashboard import (
    _bar_rows,
    _check_status,
    _fmt,
    _grouped_svg,
    build_dashboard,
    load_results,
    write_dashboard,
)


class _TagCounter(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


def _small_results():
    causal = benchmark_causal(n_rep=1, n=600, seed=0, datasets=("factory_energy",))
    extended = {"rows": [
        {"domain": "causal-extended", "study": "cox-ph", "metric": "abs_error_hazard_ratio",
         "value": 0.05, "reference": 0.0, "gap": 0.05, "passed": True},
        {"domain": "planning", "study": "forecast-backtest",
         "metric": "rmse_ratio_holt_winters_vs_seasonal_naive", "value": 0.88, "reference": 1.0,
         "gap": -0.12, "passed": True},
        {"domain": "quality", "study": "toy-check", "metric": "demonstration_failure",
         "value": 1.0, "reference": 0.0, "gap": 1.0, "passed": False},
    ]}
    return {
        "meta": {"version": "9.9.9", "seed": 0, "timestamp": "2026-01-01T00:00:00Z", "runtime_s": 1.23},
        "causal": causal,
        "or": benchmark_or(seed=0),
        "prescriptive": benchmark_prescriptive(seed=0),
        "extended": extended,
    }


class TestHelpers(unittest.TestCase):
    def test_fmt(self):
        self.assertEqual(_fmt(None), "-")
        self.assertEqual(_fmt(True), "yes")
        self.assertEqual(_fmt(False), "no")
        self.assertEqual(_fmt(7), "7")
        self.assertEqual(_fmt(0.0), "0")
        self.assertEqual(_fmt(1.23456), "1.2346")
        self.assertIn("e-16", _fmt(8.9e-16))
        self.assertEqual(_fmt(float("nan")), "nan")
        self.assertEqual(_fmt("<script>"), "&lt;script&gt;")

    def test_check_status(self):
        self.assertTrue(_check_status("max_objective_gap_vs_scipy", 1e-12)[1])
        self.assertFalse(_check_status("max_objective_gap_vs_scipy", 1e-3)[1])
        self.assertTrue(_check_status("mean_gap_to_lower_bound", 0.05)[1])
        self.assertFalse(_check_status("rel_error_Wq", 0.5)[1])
        self.assertTrue(_check_status("cost_improvement_over_best_stationary", 3.0)[1])
        self.assertTrue(_check_status("abs_error_beta", 0.04)[1])
        self.assertTrue(_check_status("something_else", 1.0)[1])

    def test_bar_rows(self):
        html = _bar_rows([{"name": "a", "v": 1.0}, {"name": "b", "v": -3.0}, {"name": "c", "v": None}], "name", "v")
        self.assertIn("bar-row", html)
        self.assertIn("width:100.0%", html)
        self.assertEqual(html.count("bar-row"), 2)
        self.assertIn('title="b"', html)
        self.assertEqual(_bar_rows([], "name", "v"), '<div class="bars"></div>')

    def test_grouped_svg(self):
        svg = _grouped_svg(["g1", "g2"], [{"name": "s1", "values": [1.0, 2.0], "color": "#fff"}], height=120, width=300)
        self.assertTrue(svg.startswith("<svg"))
        self.assertTrue(svg.endswith("</svg>"))
        self.assertEqual(svg.count("<rect"), 2 + 1)  # bars + legend swatch
        self.assertEqual(_grouped_svg([], []), "")


class TestDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = _small_results()
        cls.html = build_dashboard(cls.results)

    def test_structure_and_content(self):
        h = self.html
        self.assertTrue(h.startswith("<!DOCTYPE html>"))
        self.assertIn("<title>CausalOR Command Center</title>", h)
        self.assertIn("Causal<span>OR</span> Command Center", h)
        self.assertIn("version <b>9.9.9</b>", h)
        self.assertIn("1. Causal estimator leaderboard", h)
        self.assertIn("2. Operations research solver verification", h)
        self.assertIn("3. Prescriptive value", h)
        self.assertIn("4. Extended studies", h)
        self.assertIn("cox-ph", h)
        self.assertIn("toy-check", h)
        self.assertIn(">FAIL<", h)
        self.assertIn(">PASS<", h)
        for token in ("aipw", "naive", "simplex-lp", "job-shop-sa(FT06)", "causal_x_learner", "IV pricing"):
            self.assertIn(token, h, token)
        # self-contained: no external resources
        self.assertNotIn("http://", h)
        self.assertNotIn("https://", h)
        self.assertNotIn("<script", h)
        self.assertIn("<svg", h)
        # balanced key tags
        parser = _TagCounter()
        parser.feed(h)
        for tag in ("section", "table", "div", "svg"):
            self.assertGreater(parser.tags.count(tag), 0, tag)

    def test_kpis_present(self):
        h = self.html
        self.assertIn("Best estimator (mean RMSE)", h)
        self.assertIn("Simplex LP max gap vs HiGHS", h)
        self.assertIn("FT06 makespan (SA)", h)
        self.assertIn("Maintenance targeting lift", h)
        self.assertIn("IV pricing profit ratio", h)
        self.assertIn("Extended checks passed", h)
        self.assertIn("2/3", h)
        self.assertIn("Forecast RMSE ratio", h)

    def test_handles_empty_and_partial_results(self):
        empty = build_dashboard({"meta": {"version": "0.0.0"}})
        self.assertIn("CausalOR Command Center", empty)
        self.assertNotIn("<section", empty)
        self.assertIn("version <b>0.0.0</b>", empty)
        partial = build_dashboard({"meta": {}, "causal": {"summary": [], "rows": []}, "or": {"rows": []}})
        self.assertNotIn("<section", partial)
        # rows with None values must not crash
        weird = build_dashboard({
            "meta": {"version": "x"},
            "causal": {"summary": [{"dataset": "d", "estimator": "e", "rmse": None, "bias": None, "coverage": None}]},
            "or": {"rows": [{"model": "m", "metric": "mean_gap_to_lower_bound", "value": 0.1, "reference": None}]},
            "prescriptive": {"rows": [{"study": "pricing", "policy": "iv", "estimated_slope": -1.0}]},
        })
        self.assertIn("d", weird)
        self.assertIn("m", weird)

    def test_escaping(self):
        evil = build_dashboard({
            "meta": {"version": "<script>alert(1)</script>"},
            "causal": {"summary": [{"dataset": "<b>d</b>", "estimator": "e<", "rmse": 1.0, "bias": 0.0, "coverage": 1.0,
                                    "mean_estimate": 1.0, "truth": 1.0}]},
        })
        self.assertNotIn("<script>alert(1)</script>", evil)
        self.assertIn("&lt;script&gt;", evil)
        self.assertNotIn("<b>d</b>", evil)

    def test_write_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_dashboard(self.results, str(Path(tmp) / "sub" / "dash.html"))
            self.assertTrue(Path(path).exists())
            text = Path(path).read_text(encoding="utf-8")
            self.assertEqual(text, self.html)
            # save results and load back
            out = Path(tmp) / "results"
            out.mkdir()
            (out / "summary.json").write_text(json.dumps({"meta": self.results["meta"]}), encoding="utf-8")
            for name in ("causal", "or", "prescriptive", "extended"):
                (out / f"{name}.json").write_text(json.dumps(self.results[name], default=float), encoding="utf-8")
            loaded = load_results(str(out))
            self.assertEqual(loaded["meta"]["version"], "9.9.9")
            self.assertEqual(len(loaded["causal"]["summary"]), len(self.results["causal"]["summary"]))
            # missing pieces fall back gracefully
            partial = load_results(str(Path(tmp) / "nowhere"))
            self.assertEqual(partial["meta"], {})
            self.assertEqual(partial["or"], {"rows": [], "summary": []})

    def test_cli_dashboard_command(self):
        from causal_or.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            out.mkdir()
            (out / "summary.json").write_text(json.dumps({"meta": {"version": "1.2.3"}}), encoding="utf-8")
            (out / "causal.json").write_text(json.dumps(self.results["causal"], default=float), encoding="utf-8")
            target = Path(tmp) / "dash.html"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["dashboard", "--results", str(out), "--out", str(target)])
            self.assertEqual(code, 0)
            self.assertIn("dashboard written", buf.getvalue())
            self.assertTrue(target.exists())
            self.assertIn("CausalOR", target.read_text(encoding="utf-8"))
            # empty results directory -> graceful error code
            empty = Path(tmp) / "empty"
            empty.mkdir()
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code2 = main(["dashboard", "--results", str(empty), "--out", str(Path(tmp) / "x.html")])
            self.assertEqual(code2, 1)
            self.assertIn("no benchmark results", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
