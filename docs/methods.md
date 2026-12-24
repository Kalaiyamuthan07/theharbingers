# Prometheus — Methods

## 0. Blackout estimator (`src/prometheus/blackout/`, `src/prometheus/services/blackout.py`)

1. **Availability gate.** `visible_packets(checkpoint)` returns only packets with
   `available_step <= checkpoint`. A test injects a future packet and requires an identical forecast.
2. **Learned spread kernel.** `scripts/calibrate_cal01.py` fits
   `logit p_ij = b0 + b1 fuel + b2 moisture + b3 slope + b4 wind_toward + b5 distance` on
   `historical_transitions.csv` (scenarios 0..83). Neighbour hazards `-log(1 - p_ij)` add up, and
   `P(ignite) = 1 - exp(-scale * sum)`. The old formula stopped all spread at 30% fuel moisture,
   but organiser terrain reaches 40% and the transition data still shows ignitions there.
3. **Sensor model.** Reading densities for clear, burning and burned-out ground come from CAL01 labels at
   steps 18, 30 and 42. `quality_hint` is ignored because false-hot rates are the same at every quality level.
4. **Live fault correction.** For each source and step, the median reading on ground the estimate calls clear is
   compared with normal. The offset is subtracted. No labels are needed, so it works on BLIND feeds.
5. **Local particle filter (A6).** 256 simulated fires replay from step 0. Each 4 x 4 tile weighs and resamples them
   using readings within about 4 cells. Survivors keep their slot, so neighbouring tiles share ancestors and the
   stitched fires stay coherent. A single global weight made diversity collapse. Settings came from a 27-point
   grid on steps 18, 30 and 42. `p_new = p_affected_later - p_affected_now` holds exactly.
6. **Field reports** become packets only after an operator confirms them.
7. **Planner.** Hungarian assignment on A* routes, using threat, travel time and the scenario's own wind.
   It also names up to three cells where another observation would best reduce uncertainty.
8. **Route safety.** A route is rejected when the forecast gives 25% or more chance of active fire on it at the time
   the crew passes. The last two cells are exempt because crews work beside fire.

## 1. Physics Engine (`src/prometheus/simulation/engine.py`)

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

## 2. Data Pipeline (`src/prometheus/data/`)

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

## 3. Predictive Models (`src/prometheus/models/`, PyTorch only)

- **IgnitionMLP:** tabular PyTorch MLP predicting ignition logits, calibrated
  with post-hoc **temperature scaling** (`calibrate.py`). Compared against a
  `LogisticRegression` baseline using AUROC, PR-AUC, Brier score, and ECE.
- **ResidualSpreadUNet:** compact U-Net predicting multi-horizon (`+1h`, `+3h`,
  `+6h`) burn probabilities via a physics residual head:
  `logit(p) = logit(p_physics) + g_theta(x)`. Compared against both
  **persistence** and **physics-only MC** baselines using IoU, Dice/F1, Brier,
  and ECE.
- **Tracking:** all runs logged locally to offline MLflow
  (`sqlite:///mlruns/mlflow.db`, experiment `prometheus`).

## 4. Multi-Agent Coordination & Optimisation

- **Unit state machine (`agents/units.py`):** `IDLE`, `MOVING`, `ACTING`,
  `COOLDOWN`, `REFILL`. Config-driven via `configs/agents.yaml` (`crew`,
  `engine`, `helicopter`, `bulldozer`).
- **Strategies (`optimisation/strategies.py`):** `B0` (no intervention), `B2`
  (nearest-front greedy), `O1` (risk-weighted Hungarian assignment), `O2`
  (`O1` + look-ahead rollouts blended with `ResidualSpreadUNet` + wind-shift
  replanning), `O3` (`O2` + bulldozer permanent `FIREBREAK` lines), and `O4`, which ranks each burning cell by the
  new ignitions it would cause before burning out (`FireSim.spread_potential`). The live planner uses O4.

## 5. Evaluation & Standout Features

- **Paired robustness suite:** 6 perturbations (`nominal`, `wind_shift_90deg`,
  `humidity_drop`, `wind_spike`, `second_ignition`, `unit_loss`) evaluated on
  identical seeds across `B0, B2, O1, O2, O3`.
- **Standout API features:** ensemble uncertainty fan + CI (`POST /whatif`),
  deterministic replay hash (`config_hash`), wind-shift replan marker,
  firebreak overlay coordinates, unit dispatch explanations, Pareto curve
  (`GET /pareto`), ignition feature importance (`GET /explain/ignition`), and
  PSI drift between the organiser packet feeds (`GET /data/quality`).
