# Fireline — Methods

## 1. Physics Engine (`src/fireline/simulation/engine.py`)

Vectorised PyTorch stochastic cellular automaton on a fixed **64 × 64** grid
(`100 m × 100 m` = `1.0 ha` per cell, `10-minute` time step). States are
`UNBURNED (0)`, `BURNING (1)`, `BURNED (2)`, `SUPPRESSED (3)`, `FIREBREAK (4)`,
and `NONFUEL (5)`.

For each burning cell and each of its 8 neighbours (using pad+slice shifted
views, zero Python cell loops):

- Base spread rate `R0` scales with `fuel_density` and damps to zero at
  moisture of extinction (`(1 - (moisture / m_ext)^p)`).
- Directional wind factor `phi_wind` boosts downwind spread aligned with the
  meteorological wind vector converted to grid `(r, c)` coordinates.
- Directional slope factor `phi_slope` accelerates upslope spread and slows
  downslope spread.
- Single-neighbour probability: `p_ij = 1 - exp(-R_dir * dt / distance)`.
- Combined probability: `P_ignite = 1 - prod(1 - p_ij)`, sampled using a seeded
  `torch.Generator` for strict reproducibility.

## 2. Data Pipeline (`src/fireline/data/`)

- **Ingestion:** CSV, TSV, JSON, NPY, NPZ (plus optional XLSX, GeoTIFF, NetCDF).
- **Schema Adapter:** fuzzy alias matching + header-hint and value-range unit
  detection (`km/h`/`kt`/`mph` → `m/s`, `F`/`K` → `C`, `%` → fraction, `ft` →
  `m`, `rad` → `deg`, mathematical `towards` → meteorological `from`).
- **Ordered Cleaning:** rename → UTC timestamps → unit convert → mark impossible
  values NaN → impute (time interpolation for weather, median by fuel class for
  fuel, nearest valid cell for rasters) → deduplicate (`keep_latest`) → audit
  log (`cleaning_log.json`).
- **Validation:** fails loudly via `SchemaValidationError` on missing required
  columns, remaining NaNs, or out-of-bounds values.

## 3. Predictive Models (`src/fireline/models/`, PyTorch only)

- **IgnitionMLP:** tabular PyTorch MLP predicting ignition logits, calibrated
  with post-hoc **temperature scaling** (`calibrate.py`). Compared against a
  `LogisticRegression` baseline using AUROC, PR-AUC, Brier score, and ECE.
- **ResidualSpreadUNet:** compact U-Net predicting multi-horizon (`+1h`, `+3h`,
  `+6h`) burn probabilities via a physics residual head:
  `logit(p) = logit(p_physics) + g_theta(x)`. Compared against both
  **persistence** and **physics-only MC** baselines using IoU, Dice/F1, Brier,
  and ECE.
- **Tracking:** all runs logged locally to offline MLflow
  (`sqlite:///mlruns/mlflow.db`, experiment `fireline`).

## 4. Multi-Agent Coordination & Optimisation

- **Unit state machine (`agents/units.py`):** `IDLE`, `MOVING`, `ACTING`,
  `COOLDOWN`, `REFILL`. Config-driven via `configs/agents.yaml` (`crew`,
  `engine`, `helicopter`, `bulldozer`).
- **Strategies (`optimisation/strategies.py`):** `B0` (no intervention), `B2`
  (nearest-front greedy), `O1` (risk-weighted Hungarian assignment), `O2`
  (`O1` + look-ahead rollouts blended with `ResidualSpreadUNet` + wind-shift
  replanning), and `O3` (`O2` + bulldozer permanent `FIREBREAK` lines).

## 5. Evaluation & Standout Features

- **Paired robustness suite:** 6 perturbations (`nominal`, `wind_shift_90deg`,
  `humidity_drop`, `wind_spike`, `second_ignition`, `unit_loss`) evaluated on
  identical seeds across `B0, B2, O1, O2, O3`.
- **Standout API features:** ensemble uncertainty fan + CI (`POST /whatif`),
  deterministic replay hash (`config_hash`), wind-shift replan marker,
  firebreak overlay coordinates, unit dispatch explanations, Pareto curve
  (`GET /pareto`), ignition feature importance (`GET /explain/ignition`), and
  PSI drift report (`GET /data/drift`).
