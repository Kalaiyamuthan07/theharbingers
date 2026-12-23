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

## CLI Commands

Every command supports `--help` and `--json` via `python fireline.py`:

| Command | Description |
|---|---|
| `doctor` | Checks Python, datasets, model checkpoints, and web build |
| `start` / `gui` / `demo` | Launches the unified FastAPI + built UI server |
| `blackout --scenario <ID>` | Runs frozen `A3` particle-filter forecasts (`CAL01`, `BLIND01`, `BLIND02`), writing `.npz`/`.csv` + `manifest.json` with `config_hash` |
| `plan --scenario <ID> --step <n>` | Generates A*-routed dispatch orders for organiser units `U1`–`U6` using cleaned `terrain.csv`, `weather.csv`, and Blackout probabilities (errors on unknown scenario) |
| `evaluate` | Prints saved ablation (`A2`/`A3`/`A4`), ignition, and benchmark metrics |
| `train <model>` | Retrains `ignition_given`, `ignition`, or `spread` |
| `import <path>` | Profiles a CSV/TSV/JSON/NPY/NPZ scenario dataset |
| `parse-report "<text>"` | Parses a radio message with `rules_v2` (word boundaries, negation, `row/col`, multi-cell, `unknown` fallback; always requires operator confirmation) |
| `report <run>` | Locates a saved printable HTML handover report |

## Saved Evaluation Summary (Organiser Data First)

### 1. Blackout Hidden-State Reconstruction (`reports/blackout_cal01_eval.json`)
`CAL01` checkpoints `54, 66` (**treated as development data**), `5` seeds (`42, 1, 2, 3, 4`), `n_members = 64`, `prob_floor = 0.01`, `neg_weight = 0.25`, `configs/cal01_fit.yaml`:

| Variant | `active_now` Brier | `affected_now` IoU | `affected_now` Brier | `new_30` PR-AUC | `new_60` PR-AUC |
|---|---:|---:|---:|---:|---:|
| `constant_guess` | `0.09040` | `0.00000` | `0.44015` | `0.11475` | `0.21860` |
| `A2` (physics-only) | `0.09406` | `0.17649 ± 0.024` | `0.41652 ± 0.013` | `0.05938` | `0.09493` |
| **`A3` (equal trust — shipped)** | `0.09831 ± 0.002` | **`0.53784 ± 0.080`** | **`0.24802 ± 0.038`** | **`0.07043`** | **`0.12558`** |
| `A4` (learned trust) | `0.09768 ± 0.003` | `0.47183 ± 0.080` | `0.27984 ± 0.040` | `0.06341` | `0.11016` |

- `A3` beats `A4` across 5 seeds on `affected_now` IoU (`+0.066`), Brier (`-0.032`), and `new_30`/`new_60` PR-AUC, so **`A3` is the shipped default**.
- Frozen blind forecasts (`version: "v2_post_audit"`, `variant: "A3"`, `n_members: 96`, `seed: 42`, `config_hash: "f3220d7ccdd3d0eb"`, `git_commit: "66fe298"`): saved in `reports/blind/BLIND01/` and `reports/blind/BLIND02/`. Pre-audit outputs are preserved in `reports/blind_v1/`.

### 2. Organiser Ignition Model (`reports/ignition_given_metrics.json`)
Dataset: `data/01_raw/core_reference/historical_transitions.csv` (`is_synthetic_holdout: false`, scenario-grouped test `102..119`, `1,759` rows):

| Model | Accuracy | F1 | AUROC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `84.48%` | `0.4551` | `0.8184` | `0.5358` | `0.11302` | `0.02262` |
| HistGradientBoosting | `83.29%` | `0.4302` | `0.8095` | `0.5043` | `0.11753` | `0.02733` |
| **PyTorch `IgnitionMLP`** | `84.03%` | `0.3163` | `0.8155` | `0.5248` | `0.11370` | `0.02280` |

### 3. Dispatch Benchmarks
- **Organiser setup** (`reports/benchmark_organiser.json`, `U1`–`U6`, cleaned `terrain.csv`/`weather.csv`, `10` seeds, `max_steps = 18`, `is_synthetic_ignition: true`):
  - `B0` (no action): `127.1 ha` (`95% CI 113.5–141.5`), `0%` contained
  - `B2`, `O1`, `O2`, `O3`: `0.0 ha`, `100%` contained (`B2` `6.0` drops, `O1`/`O2`/`O3` `7.7` drops; Wilcoxon `p = 1.0` vs `B2`). Note: instantaneous step-0 action lets 6 units extinguish the 2×2 ignition before spread.
- **100-seed synthetic benchmark** (`reports/benchmark_100seeds.json`, `max_steps = 36`, `is_synthetic: true`):
  - `B0`: `865.66 ha` | `B2`: `542.12 ha` (`-37.37%` vs `B0`) | `O1`: `536.78 ha` (`-37.99%` vs `B0`; `O1 - B2 = -5.34 ha`, 95% CI `[-46.9, +30.0]`, `p = 0.133`).
- **Pareto fleet curve** (`reports/pareto_results.json`, `20` paired seeds, `O1`, `is_synthetic: true`): `n=1`: `703.1 ha`, `n=2`: `637.0 ha`, `n=3`: `537.15 ha`, `n=4`: `537.15 ha` (`O1` does not dispatch dozer `D1`).

## Appendix: External & Synthetic Model Checks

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

GitHub Actions (`.github/workflows/ci.yml`) runs both Python (`ruff` + `pytest` with `skipif` guards for absent local data) and frontend (`npm ci`, `tsc --noEmit`, `vite build`).

Docs: [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | [docs/BUILD_PLAN.md](docs/BUILD_PLAN.md) | [docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md) | [docs/UI_THEME.md](docs/UI_THEME.md) | [reports/data_audit.md](reports/data_audit.md) | [reports/external_data_audit.md](reports/external_data_audit.md)

## Known Limitations

- `CAL01` is a single labelled Blackout scenario and checkpoints `54, 66` are now development data.
- `BLIND01` and `BLIND02` have no ground-truth labels.
- In `benchmark_organiser.json`, units act immediately at step 0 without multi-step travel ETA delay, so `B2` and `O1`–`O3` tie at `0.0 ha`.
- In `benchmark_100seeds.json`, `O1 - B2` (`-5.34 ha`) is not statistically significant (`p = 0.133`).
- Adaption `Qwen/Qwen3.5-2B` win rate (`0.9962`) is on synthetic radio messages; `rules_v2` remains the default offline parser.
- Decision support only — not validated for live life-safety use.
