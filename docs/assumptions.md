"""Assumption log for ambiguous points in project.md."""

# Fireline Assumptions Log

This file records every choice made when `project.md` left a detail ambiguous.

## Step 1 — Project Scaffold & Layout Transition

1. **Coexisting earlier scaffold:** The repo originally held an initial thin scaffold (`config/`, `src/fireline/predictive/`, `src/fireline/optimize/`, `src/fireline/viz/`). Per the updated `project.md` v2, Step 1 creates the full section 5 layout (`configs/`, `src/fireline/models/`, `src/fireline/optimisation/`, `src/fireline/api/`, `web/`, `Makefile`, `.github/workflows/ci.yml`, `.agents/skills/`). Existing tests and modules are left intact until superseded by Step 2–5 so no existing passing checks break unexpectedly.
2. **Windows host without `make`:** `Makefile` is created with the exact targets (`setup`, `data`, `train`, `sim`, `bench`, `serve`, `mission`, `lint`, `test`) for Linux/macOS/CI. On this Windows machine where `make` is not on `PATH`, verification runs the exact `make test` commands (`uv run ruff check src tests` and `uv run pytest`).
3. **Wind direction convention:** Canonical `wind_dir` is meteorological — the direction in degrees clockwise from North **FROM which** the wind blows (`225°` = wind blowing from SW toward NE). Converted to `(u, v)` at the simulation boundary and tested.
4. **Cell area:** Each cell is `100 m × 100 m = 10,000 m² = 1.0 ha`.
5. **FastAPI + React serving:** Backend listens on `:8000` and serves `web/dist` statically in production; during dev, Vite runs locally against `http://localhost:8000`. All assets stay bundled locally (zero CDN links or online map tiles).
6. **MLflow tracking backend:** Switched from `file:./mlruns` to `sqlite:///mlruns/mlflow.db` because MLflow 3.18 deprecated the filesystem backend by default. Still 100% local and offline.
7. **Nilgiris terrain proxy:** Procedural fractal terrain uses Nilgiris-like elevation (`1600–2300 m`) offline so no live DEM download is required during judging.
8. **STRETCH items:** Section 12 items #11 (`MAPPO`) and #12 (`Adaption briefing generator`) remain optional stubs and are not included in the core offline path.
