# Fireline — Autonomous Wildfire Simulation & Containment Platform

Ooty Hacks 2026 — Mission 01: **The Fireline**.

An offline-capable, PyTorch-based wildfire simulation, predictive risk modeling,
multi-agent firefighting coordination, resource optimisation, and evaluation platform
built on a fixed **64 × 64** grid (**100 m/cell**, **10-minute** simulation steps).

## Quickstart

```bash
uv sync --extra dev
uv run pytest
uv run fireline simulate --strategy greedy_optimised
uv run fireline evaluate
uv run fireline train --epochs 6 --episodes 6
uv run python scripts/serve_dashboard.py
```

## Hour-12 twist adaptation

Drop organiser `.npz` / `.npy` / `.csv` files in `data/05_hour12_dropzone/` and run:

```bash
uv run python scripts/hour12_adapt.py
```

## Offline Docker deployment

```bash
docker compose -f docker/docker-compose.yml up --build
```

## Architecture & constraints

- **PyTorch only** (`FireUNet` with MC-dropout uncertainty; no TensorFlow/Keras/JAX).
- **Offline-first** NumPy physics engine (`src/fireline/simulation/physics.py`) and local Plotly/Streamlit dashboard (no tiled web basemaps).
- **Hungarian allocation** (`scipy.optimize.linear_sum_assignment`) excluding cooling-down units.
- **Dataset-agnostic ingestion** via `DatasetAdapter` (`src/fireline/data/loaders.py`).
- **Single source of truth scorecard** in `src/fireline/evaluation/metrics.py`.

## Known assumptions & limitations

- Synthetic generator provides procedural Ooty-like terrain/fuel/wind fields until real organiser data is dropped into `data/01_raw/` or `data/05_hour12_dropzone/`.
- Cellular-automata spread kernel is Rothermel-inspired rather than a full coupled fire-atmosphere CFD solver.
- Unit travel uses straight-line Euclidean speed with off-road speed proxies; road-network routing is a future extension.
