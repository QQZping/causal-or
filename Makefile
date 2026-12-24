PY ?= python3

.PHONY: test lint bench dashboard demo clean

test:
	$(PY) -m unittest discover -s tests -t . -v

bench:
	$(PY) scripts/run_benchmarks.py --out benchmarks/results

dashboard:
	$(PY) scripts/build_dashboard.py --out docs/dashboard.html

demo:
	$(PY) -m causal_or.cli demo

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf build dist *.egg-info .pytest_cache
