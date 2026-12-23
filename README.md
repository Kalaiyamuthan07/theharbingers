# Fireline

Offline wildfire simulation, state estimation, forecasting, and multi-agent containment platform (**64 × 64** grid, **100 m/cell**, **10-minute** steps). Built with **PyTorch**, **FastAPI**, and **React + Vite** in the **Field Console** dark instrument theme. Zero runtime internet calls.

## Quickstart

```bash
# 1. Install dependencies (including ML extras for training/evaluation)
uv sync --extra ml --extra dev
cd web && npm install && npm run build && cd ..

# 2. Verify environment & train organiser ignition checkpoint if missing
uv run python fireline.py train ignition_given
uv run python fireline.py doctor --json

# 3. Start the local app (serves API + built UI on one port)
uv run python fireline.py start --port 8000
```

Open `http://127.0.0.1:8000/`.

Offline mode (after initial install):
```bash
uv run --offline --no-sync python fireline.py start --port 8000
```

When hosted statically without the API, `ScorecardTab` falls back to recorded run JSONs in `web/public/demo/` and shows a `RECORDED RUN · API OFFLINE` status pill.

## Saved Evaluation Summary (Organiser Data First)

### 1. Blackout Hidden-State Reconstruction (`reports/blackout_cal01_eval.json`)
`CAL01` checkpoints `54, 66` (**treated as development data**), `5` seeds (`42, 1, 2, 3, 4`), `n_members = 64`, `prob_floor = 0.01`, `neg_weight = 0.25`, `configs/cal01_fit.yaml` — **after fixing the flipped North/South wind sign (`+row = North`) and tie-safe `_pr_auc_numpy`**:

| Variant | `active_now` Brier | `active_now` PR-AUC | `affected_now` IoU | `affected_now` Brier | `new_30` PR-AUC | `new_60` PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `constant_guess` (true base rate) | `0.09040` | `0.09790` | `0.00000` | `0.44015` | `0.05715` | `0.10145` |
| `A2` (physics-only) | `0.09159` | `0.13809` | `0.22802` | `0.36828` | `0.06815` | `0.11771` |
| `A3` (equal trust) | `0.08346` | `0.29680` | **`0.71298`** | **`0.13945`** | `0.18074` | `0.33253` |
| **`A4` (learned source trust)** | **`0.07977`** | **`0.33132`** | `0.70346` | `0.14594` | **`0.20846`** | **`0.36870`** |

- Both `A3` and `A4` now beat `constant_guess` and `A2` on every metric (**3.2×–3.6× chance PR-AUC** on `new_30` and `new_60`).
- Old blind outputs are archived in `archive/blind_v1/` and `archive/blind_v2/`. Current frozen blind forecasts (`v3_wind_fix`, `A4`, `n=96`, `seed=42`, `+row = North`) are saved in `reports/blind/BLIND01/` and `reports/blind/BLIND02/`.

### 2. Organiser Dispatch Benchmark (`reports/benchmark_organiser.json`)
`100` paired seeds (`base_seed = 2000`, `max_steps = 30`), organiser `resources.csv` (`U1`–`U6`), cleaned `terrain.csv` & `weather.csv`, **`detection_delay_steps = 4` (40 min)**, and **physical multi-step travel time** from each unit's `start_cell` (`is_synthetic_ignition: true`):

| Strategy | Mean Burned (ha) | 95% CI | Contained | Drops | Travel (km) | vs `B0` | Paired `diff vs B2` | Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (no action) | `281.34` | `270.5–291.5` | `0%` | `0.0` | `0.00` | `0%` | `+184.83 ha` | `< 1e-6` |
| `B2` (greedy nearest) | `96.51` | `82.8–109.6` | `27%` | `64.45` | `32.09` | `-65.70%` | — | — |
| **`O1` (risk-weighted)** | **`47.51`** | **`38.3–57.5`** | **`76%`** | **`41.46`** | **`29.02`** | **`-83.11%`** | **`-49.00 ha` (`[-61.5, -36.8]`)** | **`< 1e-6`** |

### 3. Organiser Ignition Model (`reports/ignition_given_metrics.json`)
Dataset: `data/01_raw/core_reference/historical_transitions.csv` (`is_synthetic_holdout: false`, scenario-grouped test `102..119`, `1,759` rows):

| Model | Threshold Rule | Accuracy | F1 | AUROC | PR-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | Default `0.50` (saved) | **`84.48%`** | `0.4551` | **`0.8184`** | **`0.5358`** | **`0.11302`** | **`0.02262`** |
| HistGradientBoosting | Default `0.50` (saved) | `83.29%` | `0.4302` | `0.8095` | `0.5043` | `0.11753` | `0.02733` |
| PyTorch `IgnitionMLP` | Old: max val **acc** (`0.60`) | `84.03%` | `0.3163` | `0.8155` | `0.5248` | `0.11370` | `0.02280` |
| PyTorch `IgnitionMLP` | New: max val **F1** (`0.24`) | `78.68%` | **`0.5186`** | `0.8155` | `0.5248` | `0.11370` | `0.02280` |

- **Honest comparison:** On these 5 tabular features, **Logistic Regression wins every threshold-free metric** (`AUROC`, `PR-AUC`, `Brier`, `ECE`). Switching `IgnitionMLP`'s threshold from max-accuracy (`0.60`) to max-F1 on validation (`0.24`) raises test F1 from `0.3163` to `0.5186` (`+0.202`).
- **Disclosure:** Test scenarios `102..119` were previously inspected before changing the threshold selection rule from validation accuracy to validation F1. `scripts/train_ignition_given.py` now tunes F1 thresholds strictly on validation (`84..101`) for all three models.

### 4. Fleet Size Pareto Curve (`reports/pareto_results.json`)
`20` paired seeds (`O1`, `max_steps = 36`, `is_synthetic: true`): `n=1: 703.1 ha`, `n=2: 637.0 ha`, `n=3: 537.15 ha`, `n=4: 537.15 ha` (`O1` does not dispatch dozer `D1`).

## Appendix: External & Synthetic Benchmarks

| Dataset / Task | Type | Holdout | Model | Key Metric |
|---|---|---|---|---|
| **Algerian Forest Fires** | External real (`243` rows) | 5-fold stratified CV | `IgnitionMLP` | `95.47%` acc, `0.9936` AUROC, `0.04206` Brier |
| **UCI Forest Covertype** | External real (`50k` sample, 7 classes) | `40k / 10k` split | `FuelCoverMLP` | `81.45%` acc |
| **Synthetic Ignition** | Synthetic (`is_synthetic: true`) | `3,750` test rows | `IgnitionMLP` | `88.51%` acc, `0.9499` AUROC |
| **Synthetic Spread +6h** | Synthetic (`is_synthetic: true`) | `72` test episodes | `ResidualSpreadUNet` | `96.39%` acc, `0.8620` IoU |
| **Adaption Report Reader** | Synthetic (`1,200` rows) | AutoScientist run `03a52922-...` | `Qwen/Qwen3.5-2B` | `win_rate: 99.62%` |

## Tests & CI

```bash
uv run ruff check src tests
uv run pytest
cd web && npx tsc --noEmit && npm run build
```

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff`, `pytest`, a `git status --porcelain` cleanliness check (ensuring tests never overwrite tracked files), and the frontend `tsc --noEmit` + `vite build` job.

## Repository Layout Notes
- `web/src/App.tsx` was split into focused components under `web/src/components/` (`LivePredictTab.tsx`, `SimulateTab.tsx`, `ScorecardTab.tsx`, `WhatIfTab.tsx`, `DataTab.tsx`, `gridCanvas.ts`).
- Pre-audit blind forecasts were moved from `reports/blind_v1/` to `archive/blind_v1/`.
- Empty duplicate `data/raw/` and `data/interim/` directories were removed.

## Known Limitations
- `CAL01` is a single labelled Blackout scenario and checkpoints `54, 66` are now development data.
- `BLIND01` and `BLIND02` have no ground-truth labels; current files in `reports/blind/` use `v3_wind_fix` (`+row = North`, `A4`, `n=96`).
- `scripts/train_ignition_given.py` requires the optional `ml` extra (`scikit-learn`).
- Decision support only — not validated for live life-safety use.
