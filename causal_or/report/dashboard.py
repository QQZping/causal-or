"""Static HTML dashboard rendered from benchmark results (no external assets)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_CSS = """
:root {
  --bg: #0b1220; --panel: #111a2e; --panel-2: #16223a; --line: #22314d;
  --text: #e6edf7; --muted: #93a4bf; --accent: #2dd4bf; --blue: #60a5fa;
  --amber: #fbbf24; --red: #f87171; --green: #34d399; --purple: #a78bfa;
}
* { box-sizing: border-box; }
body { margin: 0; background: radial-gradient(1200px 600px at 20% -10%, #16233f 0%, var(--bg) 60%);
  color: var(--text); font: 15px/1.55 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 36px 24px 64px; }
header.hero { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-end; justify-content: space-between; margin-bottom: 26px; }
h1 { font-size: 30px; letter-spacing: -0.02em; margin: 0 0 6px; font-weight: 700; }
h1 span { color: var(--accent); }
.subtitle { color: var(--muted); margin: 0; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { background: var(--panel); border: 1px solid var(--line); color: var(--muted);
  padding: 5px 11px; border-radius: 999px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.chip b { color: var(--text); font-weight: 600; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 30px; }
.kpi { background: linear-gradient(180deg, var(--panel-2), var(--panel)); border: 1px solid var(--line);
  border-radius: 14px; padding: 16px 18px; }
.kpi .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; }
.kpi .value { font-size: 27px; font-weight: 700; margin: 6px 0 2px; font-variant-numeric: tabular-nums; }
.kpi .hint { color: var(--muted); font-size: 12.5px; }
section { margin-top: 34px; }
h2 { font-size: 19px; margin: 0 0 4px; letter-spacing: -0.01em; }
.section-note { color: var(--muted); margin: 0 0 14px; font-size: 13.5px; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
.card h3 { margin: 0 0 4px; font-size: 15px; }
.card .hint { color: var(--muted); font-size: 12.5px; margin-bottom: 12px; }
.bar-row { display: grid; grid-template-columns: 150px 1fr 74px; gap: 10px; align-items: center; margin: 7px 0; font-size: 13px; }
.bar-row .name { color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.track { background: #0d1626; border-radius: 6px; height: 12px; overflow: hidden; border: 1px solid #1b2942; }
.fill { height: 100%; border-radius: 5px; background: linear-gradient(90deg, #2563eb, #2dd4bf); }
.fill.bias { background: linear-gradient(90deg, #b45309, #fbbf24); }
.bar-row .num { text-align: right; font-variant-numeric: tabular-nums; color: var(--text); }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--line); }
th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: none; }
.tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
.tag.ok { background: rgba(52, 211, 153, 0.14); color: var(--green); }
.tag.warn { background: rgba(251, 191, 36, 0.14); color: var(--amber); }
.tag.bad { background: rgba(248, 113, 113, 0.14); color: var(--red); }
.checks { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; }
.check { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 13px 14px; }
.check .model { font-size: 12.5px; color: var(--muted); }
.check .metric { font-size: 14px; font-weight: 600; margin: 3px 0 8px; word-break: break-word; }
.check .val { font-size: 21px; font-weight: 700; font-variant-numeric: tabular-nums; }
.check .ref { font-size: 12px; color: var(--muted); margin-top: 2px; }
svg text { fill: var(--muted); font-size: 11.5px; font-family: inherit; }
svg .val-label { fill: var(--text); font-weight: 600; }
footer { margin-top: 46px; color: var(--muted); font-size: 12.5px; border-top: 1px solid var(--line); padding-top: 16px; }
code { background: #0d1626; border: 1px solid var(--line); border-radius: 6px; padding: 1px 6px; font-size: 12.5px; color: #cbd5e1; }
.scroll { overflow-x: auto; }
"""


def _esc(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v == 0:
            return "0"
        if abs(v) < 1e-3 or abs(v) >= 1e5:
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    return _esc(v)


def _status(class_name: str, ok: bool) -> str:
    return f'<span class="tag {"ok" if ok else "bad"}">{_esc(class_name)}</span>'


# ---------------------------------------------------------------------------
# Chart helpers (inline SVG / HTML bars)
# ---------------------------------------------------------------------------
def _bar_rows(rows: Sequence[Dict[str, Any]], label_key: str, value_key: str, unit: str = "",
              cls: str = "", digits: int = 4) -> str:
    """Horizontal HTML bar list; bar length is relative to the largest absolute value."""
    vals = [abs(float(r[value_key])) for r in rows if r.get(value_key) is not None]
    vmax = max(vals) if vals else 1.0
    vmax = vmax if vmax > 0 else 1.0
    out = ['<div class="bars">']
    for r in rows:
        v = r.get(value_key)
        if v is None:
            continue
        pct = min(100.0, abs(float(v)) / vmax * 100.0)
        out.append(
            '<div class="bar-row">'
            f'<div class="name" title="{_esc(r[label_key])}">{_esc(r[label_key])}</div>'
            f'<div class="track"><div class="fill {cls}" style="width:{pct:.1f}%"></div></div>'
            f'<div class="num">{_fmt(v, digits)}{_esc(unit)}</div>'
            "</div>"
        )
    out.append("</div>")
    return "".join(out)


def _grouped_svg(groups: Sequence[str], series: Sequence[Dict[str, Any]], height: int = 250, width: int = 520) -> str:
    """Grouped vertical bar chart in inline SVG.

    ``series`` is a list of ``{"name": str, "values": [float, ...], "color": str}`` all of
    the same length as ``groups``.
    """
    if not groups or not series:
        return ""
    n = len(groups)
    k = len(series)
    pad_l, pad_r, pad_t, pad_b = 46, 10, 18, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    vmax = max([abs(v) for s in series for v in s["values"]] + [1e-9])
    if vmax < 0:
        vmax = 1.0
    gw = plot_w / n
    bw = gw * 0.72 / k
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">']
    # gridlines
    for step in range(5):
        y = pad_t + plot_h * step / 4.0
        val = vmax * (1 - step / 4.0)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#1f2c45" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end">{val:.2g}</text>')
    for gi, g in enumerate(groups):
        x0 = pad_l + gi * gw + (gw - bw * k) / 2.0
        for si, s in enumerate(series):
            v = float(s["values"][gi])
            h = abs(v) / vmax * plot_h
            x = x0 + si * bw
            y = pad_t + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bw - 3, 2):.1f}" height="{max(h, 0.5):.1f}" rx="2" fill="{s["color"]}"/>')
            label = f"{v:.3g}" if abs(v) < 100 else f"{v:.1f}"
            parts.append(f'<text class="val-label" x="{x + (bw - 3) / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle">{label}</text>')
        parts.append(f'<text x="{pad_l + gi * gw + gw / 2:.1f}" y="{height - 14}" text-anchor="middle">{_esc(g)}</text>')
    # legend
    lx = pad_l
    for s in series:
        parts.append(f'<rect x="{lx}" y="{height - 8}" width="10" height="4" rx="2" fill="{s["color"]}"/>')
        parts.append(f'<text x="{lx + 15}" y="{height - 4}" text-anchor="start" style="font-size:10.5px">{_esc(s["name"])}</text>')
        lx += 18 + 7.2 * len(s["name"])
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Pass/fail heuristics for OR solver checks
# ---------------------------------------------------------------------------
def _check_status(metric: str, value: float) -> tuple:
    """Return ``(label, ok)`` for a solver check given its metric name and value."""
    m = metric.lower()
    if "gap_vs_scipy" in m or "optimality_violations" in m or "gap_vs_dp" in m:
        return ("exact", abs(value) < 1e-6)
    if "max_objective_gap" in m:
        return ("exact", abs(value) < 1e-6)
    if m.startswith("mean_gap_to_lower_bound") or "makespan" in m or "rel_error" in m:
        return ("within tolerance", abs(value) < 0.2)
    if "improvement" in m:
        return ("gain", value >= 0)
    if "abs_error_beta" in m:
        return ("recovered", abs(value) < 0.3)
    return ("ok", True)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def _kpis(results: Dict[str, Any]) -> str:
    causal_summary = results.get("causal", {}).get("summary", [])
    kpis = []
    # best estimator by mean RMSE across datasets
    by_est: Dict[str, List[float]] = {}
    for row in causal_summary:
        if row.get("rmse") is not None:
            by_est.setdefault(row["estimator"], []).append(float(row["rmse"]))
    if by_est:
        best = min(by_est.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
        worst = max(by_est.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
        kpis.append(("Best estimator (mean RMSE)", _fmt(sum(best[1]) / len(best[1])),
                     f"<b>{_esc(best[0])}</b> vs naive {_fmt(sum(worst[1]) / len(worst[1]))}"))
    or_rows = {r.get("model"): r for r in results.get("or", {}).get("rows", [])}
    if "simplex-lp" in or_rows:
        kpis.append(("Simplex LP max gap vs HiGHS", _fmt(or_rows["simplex-lp"].get("value")),
                     "25 random LPs, 6 variables, 8 constraints"))
    if "job-shop-sa(FT06)" in or_rows:
        r = or_rows["job-shop-sa(FT06)"]
        kpis.append(("FT06 makespan (SA)", _fmt(r.get("value"), 1),
                     f"best known {_fmt(r.get('reference'), 1)} | gap {100 * float(r.get('gap', 0)):.1f}%"))
    targeting = [r for r in results.get("prescriptive", {}).get("rows", [])
                 if r.get("study") == "maintenance_targeting" and r.get("policy") == "causal_x_learner"]
    if targeting:
        lift = targeting[0].get("lift_vs_random")
        if lift is not None:
            kpis.append(("Maintenance targeting lift", f"{100 * float(lift):.0f}%",
                         "X-learner vs random allocation, same budget"))
    pricing = {r["policy"]: r for r in results.get("prescriptive", {}).get("rows", []) if r.get("study") == "pricing"}
    if "iv_controls" in pricing:
        kpis.append(("IV pricing profit ratio", _fmt(pricing["iv_controls"].get("profit_ratio"), 3),
                     f"price error {_fmt(pricing['iv_controls'].get('price_error'), 2)} vs OLS "
                     f"{_fmt(pricing.get('ols_no_controls', {}).get('price_error'), 2)}"))
    ext_rows = results.get("extended", {}).get("rows", [])
    if ext_rows:
        n_pass = sum(1 for r in ext_rows if r.get("passed"))
        kpis.append(("Extended checks passed", f"{n_pass}/{len(ext_rows)}",
                     "econometrics, planning, quality and reliability growth"))
        forecast_rows = [r for r in ext_rows if r.get("study") == "forecast-backtest"]
        if forecast_rows:
            kpis.append(("Forecast RMSE ratio", _fmt(forecast_rows[0].get("value"), 3),
                         "Holt-Winters / seasonal naive (lower is better)"))
    if not kpis:
        return ""
    cards = []
    for label, value, hint in kpis:
        cards.append(f'<div class="kpi"><div class="label">{_esc(label)}</div>'
                     f'<div class="value">{_esc(value)}</div><div class="hint">{hint}</div></div>')
    return '<div class="kpis">' + "".join(cards) + "</div>"


def _causal_section(results: Dict[str, Any]) -> str:
    summary = results.get("causal", {}).get("summary", [])
    if not summary:
        return ""
    datasets = []
    for row in summary:
        if row["dataset"] not in datasets:
            datasets.append(row["dataset"])
    cards = []
    for ds in datasets:
        rows = [r for r in summary if r["dataset"] == ds]
        rmse_rows = sorted(rows, key=lambda r: r.get("rmse") or 0.0)
        bias_rows = sorted(rows, key=lambda r: abs(r.get("bias") or 0.0))
        cards.append(
            '<div class="card">'
            f"<h3>{_esc(ds)}</h3>"
            '<div class="hint">RMSE of the ATE estimate (lower is better)</div>'
            + _bar_rows(rmse_rows, "estimator", "rmse")
            + '<div class="hint" style="margin-top:14px">Absolute bias (lower is better)</div>'
            + _bar_rows(bias_rows, "estimator", "bias", cls="bias")
            + "</div>"
        )
    head = ("<tr><th>dataset</th><th>estimator</th><th class='num'>estimate mean</th><th class='num'>truth</th>"
            "<th class='num'>bias</th><th class='num'>RMSE</th><th class='num'>coverage</th>"
            "<th class='num'>CI width</th><th class='num'>runtime ms</th></tr>")
    body = []
    for r in summary:
        cov = r.get("coverage")
        cov_tag = _status(f"{100 * cov:.0f}%", cov is not None and cov >= 0.8) if cov is not None else "-"
        body.append(
            "<tr>"
            f"<td>{_esc(r['dataset'])}</td><td>{_esc(r['estimator'])}</td>"
            f"<td class='num'>{_fmt(r.get('mean_estimate'))}</td><td class='num'>{_fmt(r.get('truth'))}</td>"
            f"<td class='num'>{_fmt(r.get('bias'))}</td><td class='num'>{_fmt(r.get('rmse'))}</td>"
            f"<td class='num'>{cov_tag}</td><td class='num'>{_fmt(r.get('mean_ci_width'))}</td>"
            f"<td class='num'>{_fmt(r.get('mean_runtime_ms'), 1)}</td>"
            "</tr>"
        )
    return (
        '<section id="causal"><h2>1. Causal estimator leaderboard</h2>'
        '<p class="section-note">Confounded observational datasets, 5 replications each. '
        "The naive difference in means is severely biased; doubly robust and meta-learners recover the ATE.</p>"
        '<div class="grid-2">' + "".join(cards) + "</div>"
        '<div class="card scroll" style="margin-top:16px"><table><thead>' + head + "</thead><tbody>"
        + "".join(body) + "</tbody></table></div></section>"
    )


def _or_section(results: Dict[str, Any]) -> str:
    rows = results.get("or", {}).get("rows", [])
    if not rows:
        return ""
    cards = []
    for r in rows:
        label, ok = _check_status(r.get("metric", ""), float(r.get("value", 0.0)))
        ref = r.get("reference")
        extra = ""
        if r.get("extra"):
            extra = "<div class='ref'>" + _esc(", ".join(f"{k}={v:.4g}" if isinstance(v, (int, float)) else f"{k}={v}"
                                                          for k, v in r["extra"].items())) + "</div>"
        cards.append(
            '<div class="check">'
            f'<div class="model">{_esc(r.get("model"))}</div>'
            f'<div class="metric">{_esc(r.get("metric"))}</div>'
            f'<div class="val">{_fmt(r.get("value"))} {_status(label, ok)}</div>'
            f'<div class="ref">reference: {_fmt(ref)}' + (f" | instances: {_esc(r['instances'])}" if r.get("instances") else "") + "</div>"
            + extra + "</div>"
        )
    return (
        '<section id="or"><h2>2. Operations research solver verification</h2>'
        '<p class="section-note">Every solver is checked against an independent reference: HiGHS, exact DP, '
        "brute-force enumeration, closed-form queueing formulas or simulation.</p>"
        '<div class="checks">' + "".join(cards) + "</div></section>"
    )


def _prescriptive_section(results: Dict[str, Any]) -> str:
    rows = results.get("prescriptive", {}).get("rows", [])
    if not rows:
        return ""
    # Maintenance targeting chart: pick causal rows + blanket + oracle
    mt = [r for r in rows if r.get("study") == "maintenance_targeting"]
    svg = ""
    if mt:
        labels = []
        causal_vals, blanket_vals, oracle_vals = [], [], []
        groups = []
        for policy in ("t_learner", "x_learner"):
            c = next((r for r in mt if r.get("policy") == f"causal_{policy}"), None)
            if c is None:
                continue
            groups.append(policy)
            causal_vals.append(float(c.get("benefit", 0.0)))
            blanket_vals.append(float(c.get("blanket_benefit", 0.0)))
        if groups:
            random_vals = [float(mt[0].get("random_expected_benefit", 0.0))] * len(groups)
            svg = _grouped_svg(
                groups,
                [
                    {"name": "causal targeting", "values": causal_vals, "color": "#2dd4bf"},
                    {"name": "blanket", "values": blanket_vals, "color": "#f59e0b"},
                    {"name": "random (expected)", "values": random_vals, "color": "#64748b"},
                ],
            )
    # pricing cards
    pricing = [r for r in rows if r.get("study") == "pricing"]
    price_rows = ""
    if pricing:
        tr = []
        for r in pricing:
            tr.append(
                "<tr>"
                f"<td>{_esc(r.get('policy'))}</td>"
                f"<td class='num'>{_fmt(r.get('estimated_slope'))}</td>"
                f"<td class='num'>{_fmt(r.get('price'), 2)}</td>"
                f"<td class='num'>{_fmt(r.get('price_error'), 2)}</td>"
                f"<td class='num'>{_fmt(r.get('profit_ratio'), 3)}</td>"
                "</tr>"
            )
        price_rows = (
            '<div class="card"><h3>Causal pricing (endogenous price, cost-shock instrument)</h3>'
            '<div class="hint">True slope -1.8, marginal cost 10, true optimal price 38.33. '
            "IV with controls lands at the optimum; OLS demand estimates are attenuated.</div>"
            "<table><thead><tr><th>method</th><th class='num'>slope</th><th class='num'>price</th>"
            "<th class='num'>price error</th><th class='num'>profit ratio</th></tr></thead><tbody>"
            + "".join(tr) + "</tbody></table></div>"
        )
    alloc = [r for r in rows if r.get("study") == "allocation"]
    alloc_html = ""
    if alloc:
        a = alloc[0]
        alloc_html = (
            '<div class="card"><h3>Budget allocation</h3><div class="hint">Uplift targeting under a budget: '
            "exact knapsack DP vs benefit/cost greedy.</div>"
            f"<table><tbody><tr><td>knapsack DP benefit</td><td class='num'>{_fmt(a.get('benefit'), 2)}</td></tr>"
            f"<tr><td>greedy benefit</td><td class='num'>{_fmt(a.get('greedy_benefit'), 2)}</td></tr>"
            f"<tr><td>DP improvement over greedy</td><td class='num'>{100 * float(a.get('lift_vs_random', 0.0)):.2f}%</td></tr>"
            "</tbody></table></div>"
        )
    mt_table = ""
    if mt:
        rows_html = []
        for r in mt:
            rows_html.append(
                "<tr>"
                f"<td>{_esc(r.get('policy'))}</td>"
                f"<td class='num'>{_fmt(r.get('pehe'))}</td>"
                f"<td class='num'>{_fmt(r.get('qini'), 1)}</td>"
                f"<td class='num'>{_fmt(r.get('benefit'), 1)}</td>"
                f"<td class='num'>{_fmt(r.get('random_expected_benefit'), 1)}</td>"
                f"<td class='num'>{_fmt(r.get('lift_vs_random'), 3)}</td>"
                "</tr>"
            )
        mt_table = (
            '<div class="card" style="margin-top:16px"><h3>Maintenance targeting under the same budget</h3>'
            "<div class='hint'>Benefit is estimated avoided-downtime summed over the scheduled fleet.</div>"
            "<div class='scroll'><table><thead><tr><th>policy</th><th class='num'>PEHE</th><th class='num'>Qini</th>"
            "<th class='num'>benefit</th><th class='num'>random expected</th><th class='num'>lift vs random</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div></div>"
        )
    chart_card = ""
    if svg:
        chart_card = (
            '<div class="card"><h3>Targeting vs blanket vs random</h3>'
            '<div class="hint">Total benefit of the 6-period maintenance schedule under identical budgets.</div>'
            + svg + "</div>"
        )
    return (
        '<section id="prescriptive"><h2>3. Prescriptive value</h2>'
        '<p class="section-note">Causal estimates converted into decisions: maintenance portfolios, '
        "prices and budget allocations.</p>"
        '<div class="grid-2">' + chart_card + price_rows + "</div>" + mt_table
        + (f'<div style="margin-top:16px">{alloc_html}</div>' if alloc_html else "")
        + "</section>"
    )


def _extended_section(results: Dict[str, Any]) -> str:
    rows = results.get("extended", {}).get("rows", [])
    if not rows:
        return ""
    trs = []
    for r in rows:
        ok = bool(r.get("passed"))
        trs.append(
            "<tr>"
            f"<td>{_esc(r.get('domain', ''))}</td>"
            f"<td>{_esc(r.get('study', ''))}</td>"
            f"<td>{_esc(r.get('metric', ''))}</td>"
            f"<td class='num'>{_fmt(r.get('value'))}</td>"
            f"<td class='num'>{_fmt(r.get('reference'))}</td>"
            f"<td class='num'>{_fmt(r.get('gap'))}</td>"
            f"<td>{_status('PASS' if ok else 'FAIL', ok)}</td>"
            "</tr>"
        )
    n_pass = sum(1 for r in rows if r.get("passed"))
    return (
        '<section id="extended"><h2>4. Extended studies: econometrics, planning and quality</h2>'
        f'<p class="section-note">{n_pass}/{len(rows)} checks passed. Survival analysis, meta-analysis, '
        "power calibration, mediation, dose-response and staggered DiD; forecasting backtests, lot sizing, "
        "MRP netting, packing, crashing, routing, location and MDPs; SPC, capability, DOE and reliability growth.</p>"
        '<div class="card scroll"><table><thead><tr><th>domain</th><th>study</th><th>metric</th>'
        "<th class='num'>value</th><th class='num'>reference</th><th class='num'>gap</th><th>status</th>"
        "</tr></thead><tbody>" + "".join(trs) + "</tbody></table></div></section>"
    )


def build_dashboard(results: Dict[str, Any], title: str = "CausalOR Command Center") -> str:
    """Render a complete self-contained HTML dashboard from benchmark results."""
    meta = results.get("meta", {})
    chips = (
        f'<span class="chip">version <b>{_esc(meta.get("version", "?"))}</b></span>'
        f'<span class="chip">seed <b>{_esc(meta.get("seed", "?"))}</b></span>'
        f'<span class="chip">generated <b>{_esc(meta.get("timestamp", "?"))}</b></span>'
        f'<span class="chip">runtime <b>{_fmt(meta.get("runtime_s"), 2)} s</b></span>'
    )
    body = "".join([
        _causal_section(results),
        _or_section(results),
        _prescriptive_section(results),
        _extended_section(results),
    ])
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n<div class=\"wrap\">\n"
        '<header class="hero"><div>'
        f"<h1>Causal<span>OR</span> Command Center</h1>"
        '<p class="subtitle">Industrial Operations Research x Causal Inference &mdash; benchmark dashboard</p>'
        f"</div><div class=\"chips\">{chips}</div></header>\n"
        + _kpis(results)
        + body
        + "\n<footer>Generated by <code>causal-or</code>. Reproduce with "
          "<code>python scripts/run_benchmarks.py</code> then <code>python scripts/build_dashboard.py</code>. "
          "All numbers come from deterministic synthetic data and seeds.</footer>\n"
        "</div>\n</body>\n</html>\n"
    )


def write_dashboard(results: Dict[str, Any], out_path: str, title: str = "CausalOR Command Center") -> str:
    """Write the dashboard HTML to ``out_path`` and return the path as a string."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_dashboard(results, title=title), encoding="utf-8")
    return str(p)


def load_results(results_dir: str) -> Dict[str, Any]:
    """Load ``causal.json``, ``or.json``, ``prescriptive.json`` and ``summary.json``."""
    d = Path(results_dir)
    meta = {}
    if (d / "summary.json").exists():
        meta = json.loads((d / "summary.json").read_text(encoding="utf-8")).get("meta", {})
    out: Dict[str, Any] = {"meta": meta}
    for name in ("causal", "or", "prescriptive", "extended"):
        p = d / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
        else:
            out[name] = {"rows": [], "summary": []}
    return out
