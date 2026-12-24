.PHONY: setup serve test lint evaluate bench

setup:
	uv sync --extra ml --extra dev
	cd web && npm ci && npm run build

serve:
	uv run python prometheus.py start

lint:
	uv run ruff check src tests

test: lint
	uv run pytest

evaluate:
	uv run python prometheus.py evaluate --run

bench:
	uv run python scripts/benchmark_organiser.py
	uv run python scripts/benchmark_hidden_fire.py
