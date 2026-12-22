# Fireline

Offline wildfire simulation, state estimation, forecasting, and multi-agent containment platform (**64 × 64** grid, **100 m/cell**, **10-minute** steps). Built with **PyTorch**, **FastAPI**, and **React + Vite**. Zero runtime internet calls.

## Quickstart

```bash
# 1. Install dependencies
uv sync --extra ml --extra dev
cd web && npm install && npm run build && cd ..

# 2. Build/train local artifacts on a fresh clone
uv run python fireline.py train ignition_given
uv run python fireline.py doctor --json

# 3. Start the local app (serves API + built UI on one port)
uv run python fireline.py start --port 8000
```

Open `http://127.0.0.1:8000/`.

For dev mode with hot reload:
```bash
# Terminal 1 (backend)
uv run uvicorn --app-dir src fireline.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 (frontend)
cd web && npm run dev -- --host 127.0.0.1 --port 5173
```

## CLI Commands

Every command supports `--help` and `--json` via `python fireline.py`:

| Command | Description |
|---|---|
| `doctor` | Checks Python, datasets, model checkpoints, and web build |
| `start` / `gui` / `demo` | Launches the local FastAPI + built UI server |
| `blackout --scenario <ID>` | Runs frozen particle-filter forecasts (`CAL01`, `BLIND01`, `BLIND02`) and writes `.npz`/`.csv` + `manifest.json` |
| `plan --scenario <ID> --step <n>` | Prints recommended dispatch orders with plain-word reasons |
| `evaluate` | Prints saved ablation (`A2`/`A3`/`A4`), ignition, and benchmark metrics |
| `train <model>` | Retrains `ignition_given`, `ignition`, or `spread` |
| `import <path>` | Profiles a CSV/TSV/JSON/NPY/NPZ scenario dataset |
| `parse-report "<text>"` | Parses a radio message with the offline rules reader (requires operator confirmation) |
| `report <run>` | Locates a saved printable HTML handover report |

## Key Features

- **Blackout state estimator (`src/fireline/blackout/`):** Tempered particle filter over batched `FireSim` enforcing `visible_packets(checkpoint)` (`available_step <= checkpoint`), learned per-source false-alarm/miss rates, ESS logging, and `+0 / +30 / +60 min` forecast identities.
- **Dispatch & routing (`src/fireline/optimisation/`):** Hungarian unit assignment (`B0`, `B2`, `O1`, `O2`, `O3`) respecting capacity/cooldowns plus terrain-aware A* path search avoiding burning cells.
- **Live PyTorch inference (`src/fireline/models/`):** Calibrated `IgnitionMLP` (with local feature attribution) and `ResidualSpreadUNet` (with MC-dropout uncertainty).
- **Offline radio report reader (`src/fireline/reports_reader/`):** Deterministic rules parser with mandatory operator confirmation before logging (`POST /reports/parse`, `POST /reports/confirm`).
- **Build-time Adaption wrapper (`src/fireline/integrations/adaption/`):** SDK integration gated behind `ADAPTION_ENABLED=true` and `ADAPTION_API_KEY`; blocks organiser/blind data uploads.
- **Interface (`web/`):** `Situation` and `Forecast` maps with grey diagonal unobserved hatching, `Live Predict`, `Response`, `Review`, `What-If`, `Data`, and `Import`.

## Saved Evaluation Summary

- **Ignition on organiser data** (`historical_transitions.csv`, scenario-grouped test `102..119`, `is_synthetic_holdout: false`):
  - `IgnitionMLP`: **84.03%** acc, **0.8155** AUROC, **0.5248** PR-AUC, **0.1137** Brier
  - `LogisticRegression`: **84.48%** acc, **0.8184** AUROC | `HistGradientBoosting`: **83.29%** acc, **0.8095** AUROC
- **Blackout estimator** (`CAL01` held-out checkpoints `54, 66`):
  - `A4` (learned source trust) beats `A3` (equal trust) and `A2` (physics only) on `active_now` Brier (**0.1119** vs `0.1203` / `0.1538`), `new_30` PR-AUC (**0.0605**), and `new_60` PR-AUC (**0.1048**).
- **Dispatch benchmark** (`100` paired synthetic seeds):
  - `B0`: `865.66 ha` | `B2`: `542.12 ha` (`-37.37%` vs `B0`) | `O1`: **`536.78 ha`** (`-37.99%` vs `B0`; `O1 - B2 = -5.34 ha`, 95% CI `[-46.9, +30.0]`, `p = 0.133`)
- **Adaption AutoScientist report reader** (`Qwen/Qwen3.5-2B`, `1,200` strictly synthetic rows, run `03a52922-...`):
  - Status: **`succeeded`** (`1.0 / 2.0` iterations, `download_available: true`) | **`best_win_rate: 0.9962` (`99.62%`)**

## Tests

```bash
uv run pytest
```

Full technical details: [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | Build plan: [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md) | Data audit: [reports/data_audit.md](reports/data_audit.md)

## Known Limitations

- `CAL01` is a single labelled Blackout scenario; `BLIND01` and `BLIND02` have no ground truth labels.
- Spread U-Net and 100-seed dispatch benchmarks use synthetic data (`is_synthetic: true`).
- Adaption `Qwen/Qwen3.5-2B` report reader win rate (`0.9962`) is on the synthetic dataset; test on human-written radio messages before replacing the offline rules parser.
- Decision support only — not validated for live life-safety use.
