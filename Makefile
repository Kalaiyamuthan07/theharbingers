# Fireline project structure Makefile
.PHONY: setup data train sim bench serve mission test lint

setup:
	uv sync --extra dev

data:
	uv run python scripts/build_dataset.py --config configs/data.yaml

train:
	uv run python scripts/train_ignition.py --config configs/models.yaml
	uv run python scripts/train_spread.py --config configs/models.yaml

sim:
	uv run python scripts/generate_synthetic.py --config configs/sim.yaml

bench:
	uv run python scripts/run_benchmark.py --config configs/metrics.yaml

serve:
	uv run uvicorn fireline.api.app:app --host 0.0.0.0 --port 8000 --reload

mission:
	uv run python scripts/run_mission.py --config configs/missions/mission_day.yaml

lint:
	uv run ruff check src tests

test:
	uv run ruff check src tests
	uv run pytest
