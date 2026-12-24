"""Reporting helpers: HTML dashboard generation from benchmark results."""

from .dashboard import build_dashboard, load_results, write_dashboard

__all__ = ["build_dashboard", "write_dashboard", "load_results"]
