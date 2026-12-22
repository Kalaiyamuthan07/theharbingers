# Fireline — Complete Project Documentation

> **Ooty Hacks 2026 — Mission 01: The Fireline**  
> An offline-capable, PyTorch-based wildfire risk prediction, spread forecasting, multi-agent firefighting coordination, resource optimisation, and dual-evaluation platform.

---

## 1. Executive Overview

**Fireline** is an end-to-end wildfire intelligence system designed to operate with **zero internet access** at demo and mission time. It combines:

1. **A physics-based wildfire simulation engine** (`FireSim`) modelling fire ignition, elliptical wind-driven spread, slope acceleration, fuel moisture damping, suppression, and firebreaks on a fixed **64 × 64** grid (**100 m/cell**, **10-minute** time steps).
2. **Trained PyTorch predictive models** (`IgnitionMLP` for calibrated ignition probability and `ResidualSpreadUNet` for multi-horizon `+1h / +3h / +6h` spread probability with MC-dropout uncertainty).
3. **Multi-agent firefighting coordination & optimisation** (`B0`, `B2`, `O1`, `O2`, `O3`) dispatching crews, engines, helicopters, and bulldozers under capacity, cooldown, terrain, and firebreak constraints using Hungarian assignment (`scipy.optimize.linear_sum_assignment`).
4. **Dual evaluation framework** covering both **ML Accuracy metrics** (Accuracy, F1/Dice, IoU, AUROC, PR-AUC, Brier, ECE) and **Operational Scenario metrics** (paired multi-seed burned area, containment rate, assets lost, drops used, 95% bootstrap CIs, Wilcoxon signed-rank tests, and 6-perturbation robustness).
5. **Dataset-agnostic ingestion & Hour-12 adaptation** with automatic column mapping, unit conversion, cleaning logs, PSI drift detection, and printable HTML mission reports.
6. **Interactive offline web platform** (React + TypeScript + Vite backed by FastAPI/Uvicorn) featuring live PyTorch inference, animated simulation playback, dual-evaluation scorecards, explainable what-if analysis, drift monitoring, and scenario import.

---

## 2. Core Constraints & Grid Contract

| Constraint | Specification |
|---|---|
| **ML Framework** | **PyTorch only** (no TensorFlow, Keras, or JAX) |
| **Offline-First** | Zero external APIs, zero tiled web basemaps, zero external fonts/CDNs |
| **Grid Dimensions** | Fixed `64 × 64` cells |
| **Spatial Resolution** | `100 m × 100 m` per cell (`1 cell = 1 hectare`) |
| **Temporal Resolution** | `10 minutes` per simulation step (`6 steps = 1h`, `18 = 3h`, `36 = 6h`, `72 = 12h`) |
| **Wind Convention** | Meteorological **FROM** direction in degrees (e.g., `225°` blows from SW toward NE) |
| **Timestamps** | UTC |
| **Architecture Layout** | Core logic in `src/fireline/<subpackage>/`; thin CLI wrappers in `scripts/` |
| **Experiment Tracking** | Local MLflow SQLite backend (`sqlite:///mlruns/mlflow.db`, experiment `fireline`) |
| **Transparency** | Every synthetic holdout evaluation is explicitly labelled `is_synthetic_holdout: true` |

---

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        RAW["Organiser / Dropzone Files\n(CSV, TSV, JSON, NPY, NPZ)"]
        REF["Reference Fuel Table\nscott_burgan_40.csv"]
        SYN["Offline Synthetic Generator\n25k ignition + 360 spread episodes"]
    end

    subgraph Core["Fireline Core (src/fireline/)"]
        ING["Ingestion & Cleaning\n(adapter, drift PSI)"]
        SIM["FireSim Physics Engine\n(64x64, 100m, 10min)"]
        ML["PyTorch Models\nIgnitionMLP & ResidualSpreadUNet"]
        OPT["Strategies & Assignment\n(B0, B2, O1, O2, O3)"]
        EVAL["Dual Evaluation\n(ML Metrics + Paired Scenarios)"]
    end

    subgraph Serving["Serving & UI"]
        API["FastAPI Backend\n(:8000)"]
        WEB["React + Vite Dashboard\n(:5173, proxied)"]
        REP["Reports & Checkpoints\n(reports/, mlruns/)"]
    end

    RAW --> ING --> SIM
    REF --> SIM
    SYN --> ML
    SIM --> OPT --> EVAL
    ML --> API
    SIM --> API
    OPT --> API
    EVAL --> API
    ML --> REP
    EVAL --> REP
    API <--> WEB
```

---

## 4. Datasets Used

### 4.1 Generated Offline Training Datasets (`data/processed/synthetic/`)

These are generated deterministically by `scripts/generate_synthetic.py` using `generate_synthetic_datasets()` in [train.py](file:///c:/Users/Kalai/Harbingers/theharbingers/src/fireline/models/train.py) and power the current trained checkpoints:

| Dataset File | Size / Shape | Description | Label Flag |
|---|---|---|---|
| `ignition_tabular.npz` | **25,000 rows × 10 features** (`X`, `y`, `feature_names`) | Tabular wildfire ignition dataset generated from a physically grounded Rothermel/FWI-inspired danger model with realistic sensor noise and non-linear drought/wind regimes. Stratified split: `17,500` train / `3,750` val / `3,750` test. | `is_synthetic: true` |
| `spread_sequences.npz` | **360 episodes × 8 input channels × 64 × 64** (`x`, `p_physics`, `y_horizons`, `horizons_steps`) | Multi-horizon fire spread tensors simulated via `FireSim` in chunks of 60 episodes with an 8-run Monte Carlo physics baseline (`p_physics`) and ground-truth masks at `+1h` (6 steps), `+3h` (18 steps), and `+6h` (36 steps). Split: `234` train / `54` val / `72` test. | `is_synthetic: true` |

#### Ignition Dataset Features (10)
1. `temp_c` — Ambient temperature (`12°C`–`46°C`)
2. `humidity` — Relative humidity (`0.10`–`0.92`)
3. `wind_speed` — Wind speed (`0.5`–`18.0 m/s`)
4. `fuel_moisture` — Fine fuel moisture (`0.03`–`0.45`, correlated with RH + Gaussian noise)
5. `ndvi` — Vegetation/fuel load proxy (`0.10`–`0.95`)
6. `slope` — Terrain slope (`0°`–`42°`)
7. `dist_road` — Distance to nearest road (`Exp(1.2) km`)
8. `pop` — Population / human ignition pressure index (`0.0`–`1.0`)
9. `wind_x_dry` *(derived)* — `(wind_speed / 10.0) × clip(1 - fuel_moisture / 0.38, 0, 1)`
10. `vpd_proxy` *(derived)* — `(temp_c / 35.0) × (1 - humidity)`

#### Spread Input Tensor Channels (8 channels, `[B, 8, 64, 64]`)
| Channel | Content |
|---|---|
| `0` | Initial burning mask (`state == BURNING`) |
| `1` | Normalized elevation: `(elevation - 1900.0) / 400.0` |
| `2` | Fuel density (`0`–`1`) |
| `3` | Fuel moisture |
| `4` | Normalized wind speed: `wind_speed / 12.0` |
| `5` | `sin(deg2rad(wind_dir_from))` |
| `6` | `cos(deg2rad(wind_dir_from))` |
| `7` | Synthetic indicator (`1.0` for synthetic data) |

---

### 4.2 Reference & Rehearsal Data Included in Repo

| File | Purpose |
|---|---|
| [scott_burgan_40.csv](file:///c:/Users/Kalai/Harbingers/theharbingers/data/reference/scott_burgan_40.csv) | 14 representative Scott & Burgan 40 fuel model entries (`NB1`, `NB8`, `NB9`, `GR1`, `GR2`, `GR4`, `GS1`, `GS2`, `SH2`, `SH5`, `TU1`, `TU5`, `TL3`, `TL5`) with fuel load (`kg/m²`), moisture extinction, and base spread rate (`m/min`), mapped to Ooty-like proxies (shola grass, lantana scrub, eucalyptus/wattle plantations, shola forest floor). |
| [rehearsal_organizer_drop.csv](file:///c:/Users/Kalai/Harbingers/theharbingers/data/mission/rehearsal_organizer_drop.csv) | Sample organiser-style telemetry drop with intentionally messy/foreign column names and units (`ELEV_FT`, `WSPD_KMH`, `TEMP_F`, `RH_PCT`, `wind_towards`, missing values, duplicate timestamps, out-of-range humidity `150.0`) used to rehearse and test the ingestion/cleaning pipeline. |

---

### 4.3 Supplementary Real-World Datasets (Documented in [DATASETS.md](file:///c:/Users/Kalai/Harbingers/theharbingers/DATASETS.md))

These external public datasets are supported as supplementary calibration / pretraining sources (not required at offline demo time):

| Dataset | Role |
|---|---|
| **Next Day Wildfire Spread** | Curated 2D raster samples (elevation, vegetation, drought, wind, temp, humidity, prior fire → next-day fire) |
| **WildfireSpreadTS** | 607 wildfire events (2018–2021), ~13,600 daily 23-channel images |
| **SRTM 30m DEM** | Elevation → slope and aspect resampled to 100 m |
| **LANDFIRE** | Fuel model layers (FBFM40), canopy cover/height |
| **ERA5 / NOAA** | Historical wind speed/direction, temperature, humidity, precipitation |
| **NASA FIRMS** | Active fire detections for ignition realism |
| **MODIS Burned Area (MCD64A1)** | Historical burned-area growth sanity checks |

### 4.4 Organiser / Hour-12 Dropzones
- Core organiser data: `data/01_raw/` (ingested via `DatasetAdapter` in `src/fireline/data/loaders.py`).
- Hour-12 surprise twist ("the fog descends"): `data/05_hour12_dropzone/` → processed by `scripts/hour12_adapt.py`.
- Sandboxed web uploads: `data/imports/` (with filename/size safety validation) and `data/mission/`.

---

## 5. Simulation Engine (`FireSim`)

Configured solely via [sim.yaml](file:///c:/Users/Kalai/Harbingers/theharbingers/configs/sim.yaml) (no hardcoded constants):

- **Cell States:**
  - `0` — `UNBURNED`
  - `1` — `BURNING`
  - `2` — `BURNED`
  - `3` — `SUPPRESSED`
  - `4` — `FIREBREAK`
  - `5` — `NONFUEL`
- **Terrain Generation:** Procedural fractal Ooty-like elevation (`1600 m` base + `700 m` range, `4` octaves, `0.5` persistence).
- **Physics Parameters:**
  - Base spread rate `base_r0_m_per_min`: `3.2 m/min`
  - Elliptical wind elongation: `wind_coeff: 0.18`, `wind_speed_exponent: 1.2`
  - Slope acceleration: `slope_coeff: 3.5` (clamped to `[-0.5, 0.8]`)
  - Moisture damping: `moisture_extinction_default: 0.30`, `moisture_damping_power: 2.0`
  - Burn duration: `10` steps (`100 min`)
  - Suppression: multiplies ignition probability by `0.15` for `6` steps (`60 min`)
  - Spotting (optional): disabled by default, triggers above `8.0 m/s` wind within `4` cells
- **Determinism:** Controlled via seeded `torch.Generator` instances for reproducible paired comparisons and replay.

---

## 6. Machine Learning Models & Training Pipeline

Both models are pure **PyTorch**, tracked in local MLflow (`sqlite:///mlruns/mlflow.db`), and configured in [models.yaml](file:///c:/Users/Kalai/Harbingers/theharbingers/configs/models.yaml).

### 6.1 Ignition Risk Model (`IgnitionMLP`)

- **Source:** [ignition.py](file:///c:/Users/Kalai/Harbingers/theharbingers/src/fireline/models/ignition.py)
- **Architecture:** Normalized residual tabular MLP:
  - Input: `10` standardized features
  - Hidden blocks: `[128, 64, 32]`, each with `Linear → LayerNorm → SiLU → Dropout(0.15)`
  - Output: `head(net(x)) + skip(x)` (linear residual skip path from input directly to logit)
- **Training Configuration:**
  - Optimizer: `AdamW` (`lr=0.002`, `weight_decay=1e-4`)
  - Scheduler: `CosineAnnealingLR` (`40` epochs, `batch_size=128`)
  - Loss: `BCEWithLogitsLoss` with gradient norm clipping (`2.0`)
  - Checkpointing: Best validation loss snapshot
  - Post-hoc Calibration: `TemperatureScaler` fitted on validation logits (`temperature = 0.9548`)
  - Threshold Tuning: Grid search over `[0.30, 0.70]` on validation set maximizing accuracy (`threshold = 0.55`)
- **Saved Checkpoint (`reports/ignition_mlp.pt`):**
  Stores `state_dict`, `in_features`, `hidden_dims`, `dropout`, `temperature`, `threshold`, `scaler_mean`, `scaler_scale`, and `feature_names` — enabling exact, self-contained live inference.
- **Baselines Compared:** `LogisticRegression` and `HistGradientBoostingClassifier` (scikit-learn).

### 6.2 Multi-Horizon Spread Model (`ResidualSpreadUNet`)

- **Source:** [spread_net.py](file:///c:/Users/Kalai/Harbingers/theharbingers/src/fireline/models/spread_net.py)
- **Architecture:** Compact U-Net predicting **physics-residual logits** at `+1h`, `+3h`, and `+6h`:
  $$\operatorname{logit}(p) = \operatorname{logit}(p_{\text{physics}}) + g_\theta(x)$$
  - `base_channels: 24`, encoder (`24 → 48 → 96` bottleneck), transposed-conv decoder with skip connections, `BatchNorm2d`, `Dropout2d(0.15)`, zero-initialized `1×1` residual head (starts from the physics baseline).
- **Training Configuration:**
  - Optimizer: `AdamW` (`lr=0.0015`, `weight_decay=1e-4`)
  - Scheduler: `CosineAnnealingLR` (`24` epochs, `batch_size=16`)
  - Loss: Combined `0.35 × BCEWithLogits + 0.65 × Soft Dice` (boosts IoU/Dice on sparse masks)
  - **Physics-consistent Data Augmentation:** Random horizontal flips (negating `sin(wind_dir)` channel 5) and vertical flips (negating `cos(wind_dir)` channel 6)
  - Checkpointing: Best mean validation IoU across all 3 horizons
- **Uncertainty Quantification:** MC-dropout enabled at inference time (`mc_samples` configurable, default `6` in API).
- **Saved Checkpoint (`reports/spread_residual_unet.pt`):**
  Stores `state_dict`, `in_channels`, `base_channels`, `out_horizons`, and `dropout`.
- **Baselines Compared:** `persistence` (initial burning mask repeated) and `physics_only_mc` (8-run Monte Carlo physics ensemble).

### 6.3 Live Offline Inference Service
- **Source:** [predict.py](file:///c:/Users/Kalai/Harbingers/theharbingers/src/fireline/models/predict.py)
- Lazily loads and caches both `.pt` checkpoints (auto-invalidating if file `mtime` changes).
- `predict_ignition(...)` computes derived features (`wind_x_dry`, `vpd_proxy`), normalizes with the saved training scaler, applies temperature scaling, classifies risk tier (`Low` / `Moderate` / `High` / `Extreme`), and computes local **input × gradient** factor contributions via autograd.
- `predict_spread(...)` runs `FireSim` to produce the physics baseline `p_physics`, constructs the 8-channel input tensor, executes MC-dropout passes of `ResidualSpreadUNet`, and returns downsampled (`32×32`) probability, physics, and uncertainty grids plus burned-area estimates.

---

## 7. Multi-Agent Fleet & Containment Optimisation

### 7.1 Firefighting Fleet ([agents.yaml](file:///c:/Users/Kalai/Harbingers/theharbingers/configs/agents.yaml))

| Unit ID | Type | Speed (Road / Off-road) | Capacity | Action Radius | Suppress Duration | Cooldown | Refill at Water | Ignores Terrain |
|---|---|---:|---:|---:|---:|---:|---|---|
| `C1` | `crew` | 2.0 / 2.0 | 3 | 1 (3×3) | 6 steps | 2 steps | No | No |
| `E1` | `engine` | 5.0 / 1.0 | 4 | 1 (3×3) | 6 steps | 3 steps | Yes | No |
| `H1` | `helicopter` | 15.0 / 15.0 | 2 | 2 (5×5) | 6 steps | 6 steps | Yes | Yes |
| `D1` | `bulldozer` | 1.0 / 1.0 | Unlimited | 0 (line) | 0 | 0 | No | No |

### 7.2 Strategies ([strategies.py](file:///c:/Users/Kalai/Harbingers/theharbingers/src/fireline/optimisation/strategies.py))

All strategies implement the unified interface `act(ctx: StrategyContext) -> list[UnitAction]`:

| ID | Name | How It Works |
|---|---|---|
| **B0** | No Action | Baseline returning empty actions (uncontrolled spread). |
| **B2** | Nearest Front (Greedy) | Dispatches every available non-dozer unit to its closest burning cell. |
| **O1** | Risk-Weighted Hungarian | Computes **active perimeter** (burning cells adjacent to unburned fuel) + **downwind head-of-fire bonus** + ignition probability + asset value. Selects **fleet-aware targets** (seeding each unit's closest perimeter cell + top threat-to-distance cells) and solves optimal assignment via `scipy.optimize.linear_sum_assignment` (excluding cooldown/disabled units). |
| **O2** | Look-Ahead Hungarian | Runs short-horizon (`6`-step, `3`-rollout) forward look-ahead simulations every `2` steps (or immediately when wind shifts ≥ `25°`), combines with downwind head bonus, and solves fleet-aware Hungarian assignment. |
| **O3** | Look-Ahead + Firebreaks | Combines `O2` suppression dispatch with proactive **bulldozer firebreak planning** (`plan_dozer_firebreaks`) placed ahead of the fire front along the wind axis. |

---

## 8. Dual Evaluation Results

### 8.1 ML Accuracy Evaluation ([model_evaluation_full.json](file:///c:/Users/Kalai/Harbingers/theharbingers/reports/model_evaluation_full.json))
> All holdout metrics below are transparently flagged `is_synthetic_holdout: true`.

#### Ignition Risk Classification (`n_test = 3,750`)
| Model | Accuracy | Precision | Recall | F1 | AUROC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 88.13% | 0.8318 | 0.7971 | 0.8140 | 0.9466 | 0.9045 | 0.0851 | 0.0078 |
| HistGradientBoosting | 88.88% | 0.8431 | 0.8093 | 0.8259 | 0.9486 | 0.9112 | 0.0823 | 0.0113 |
| **IgnitionMLP (PyTorch, calibrated)** | **88.51%** | **0.8442** | **0.7938** | **0.8182** | **0.9499** | **0.9109** | **0.0828** | **0.0198** |

*(Before retraining, `IgnitionMLP` had **77.16%** accuracy and **0.8114** AUROC — an improvement of **+11.35%** accuracy and **+0.1385** AUROC.)*

#### Multi-Horizon Spread Forecasting (`n_test = 72` episodes)
| Horizon | Model | Accuracy | Precision | Recall | F1 / Dice | IoU | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **+1h** | Persistence | 99.13% | 1.0000 | 0.1005 | 0.1827 | 0.1005 | 0.0087 | 0.0087 |
| **+1h** | Physics Only MC | 99.58% | 0.7657 | 0.8122 | 0.7883 | 0.6505 | 0.0030 | 0.0012 |
| **+1h** | **ResidualSpreadUNet** | **99.56%** | **0.7375** | **0.8433** | **0.7868** | **0.6486** | **0.0032** | **0.0021** |
| **+3h** | Persistence | 93.37% | 1.0000 | 0.0145 | 0.0286 | 0.0145 | 0.0663 | 0.0663 |
| **+3h** | Physics Only MC | 98.29% | 0.8587 | 0.8936 | 0.8758 | 0.7791 | 0.0122 | 0.0041 |
| **+3h** | **ResidualSpreadUNet** | **98.28%** | **0.8567** | **0.8947** | **0.8753** | **0.7782** | **0.0124** | **0.0052** |
| **+6h** | Persistence | 75.92% | 1.0000 | 0.0040 | 0.0080 | 0.0040 | 0.2408 | 0.2408 |
| **+6h** | Physics Only MC | 96.39% | 0.9199 | 0.9320 | 0.9259 | 0.8620 | 0.0262 | 0.0074 |
| **+6h** | **ResidualSpreadUNet** | **96.39%** | **0.9198** | **0.9320** | **0.9259** | **0.8620** | **0.0262** | **0.0076** |

> On synthetic data generated from the exact `FireSim` kernel, `physics_only_mc` is already near the Bayes-optimal mean, so `ResidualSpreadUNet` appropriately learns a near-zero residual with zero overfitting while preserving full capacity to correct real-world physics mismatch when trained on real fire rasters.

---

### 8.2 Operational Scenario Benchmark ([benchmark_100seeds.json](file:///c:/Users/Kalai/Harbingers/theharbingers/reports/benchmark_100seeds.json))
Paired evaluation across all 5 strategies (`n_seeds = 12`, `max_steps = 36`, nominal perturbation):

| Strategy | Mean Burned (ha) | 95% Bootstrap CI | Assets Lost | Contained Rate | Mean Drops | vs B0 | vs B2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0** (No Action) | 862.25 | 652–1096 | 491.13 | 0.0% | 0.0 | Baseline | -35.24% |
| **B2** (Nearest Front) | 637.58 | 360–904 | 358.42 | 8.3% | 16.42 | **-26.06%** | Baseline |
| **O1** (Risk-Weighted Hungarian) | **578.08** | 298–849 | **331.46** | **25.0%** | **13.75** | **-32.96%** | **-9.33%** |
| **O2** (Look-Ahead Hungarian) | **601.25** | 317–874 | **342.58** | **16.7%** | **12.75** | **-30.27%** | **-5.70%** |
| **O3** (Look-Ahead + Firebreaks) | **597.00** | 316–867 | **339.92** | **16.7%** | **12.50** | **-30.76%** | **-6.37%** |

- Fixing `O1`/`O2`/`O3` with fleet-aware downwind perimeter targeting turned `O1` from **-8.3% worse** than `B2` into **+9.33% better** than `B2` with **3× higher containment rate** (25% vs 8.3%) and **16% fewer drops**.
- Statistical significance vs `B0`: Wilcoxon signed-rank `p = 0.000488` for all active strategies.

### 8.3 Perturbation Robustness Suite ([robustness_results.json](file:///c:/Users/Kalai/Harbingers/theharbingers/reports/robustness_results.json))
Evaluates strategies under 6 disturbance scenarios applied at step 10:
1. `nominal`
2. `wind_shift_90deg` (sudden 90° wind shift)
3. `humidity_drop` (fuel moisture halved, clamped to `0.03`)
4. `wind_spike` (`+6.0 m/s` gust surge)
5. `second_ignition` (new spot fire ignited at `(20, 44)`)
6. `unit_loss` (disables first active non-dozer unit mid-mission)

---

## 9. Data Ingestion, Schema Mapping & Drift Monitoring

- **Automatic Schema Profiler (`src/fireline/mission/adapter.py`, `src/fireline/scenarios/adapter.py`):**
  - Accepts `.csv`, `.tsv`, `.json`, `.npy`, `.npz` (plus sandbox safety validation against unsafe filenames/sizes).
  - Infers canonical column mappings with confidence scores (e.g., `ELEV_FT → elevation`, `WSPD_KMH → wind_speed`, `TEMP_F → temp_c`, `RH_PCT → humidity`), detects units, and flags low-confidence mappings (`< 0.65`) for human confirmation.
- **Data Cleaning Pipeline:**
  - Deduplicates timestamps (`keep_latest`), handles missing raster/weather/fuel values, clamps invalid physical values (e.g., `RH_PCT = 150 → valid range`), and writes an audit log (`*_cleaning_log.json`, `*_quality_report.json`).
- **Drift Detection (`src/fireline/monitoring/drift.py`):**
  - Computes **Population Stability Index (PSI)** per feature comparing incoming data to the synthetic training baseline (`low`, `moderate`, or `high` drift).
- **Automated Reporting:**
  - Generates printable standalone HTML reports (`reports/*_report.html`), CSV KPIs, JSON execution plans, and assumptions markdown files.

---

## 10. FastAPI Backend API Reference (`src/fireline/api/app.py`)

| Method & Endpoint | Purpose |
|---|---|
| `GET /health` | Service health check (`{"status":"ok","offline_ready":true,"version":"0.2.0"}`) |
| `POST /predict/ignition` | Live calibrated PyTorch `IgnitionMLP` inference with risk tier & local input×gradient contributions |
| `POST /predict/spread` | Live PyTorch `ResidualSpreadUNet` inference (`+1h/+3h/+6h`) with MC-dropout uncertainty & physics comparison |
| `POST /simulate` | Runs a full episode for a chosen strategy/seed/max_steps; returns elevation, frames, `unit_frames`, `burning_series`, `burned_series`, and KPIs |
| `POST /whatif` | Sub-second ensemble fan with wind shift replan marker, `unit_explanations`, and `firebreak_cells` |
| `GET /evaluate/suite` | Unified dual-evaluation scorecard (`accuracy_eval`, `scenario_benchmark`, `robustness`) |
| `GET /models` | Raw model evaluation metrics (`reports/model_evaluation_full.json`) |
| `GET /compare` | Paired strategy benchmark summary with 95% CIs & Wilcoxon p-values |
| `GET /robustness` | 6-perturbation robustness summary |
| `GET /pareto` | Fleet size (1–4 units) burned-area Pareto curve |
| `GET /explain/ignition` | Global first-layer weight magnitude feature importance from `ignition_mlp.pt` |
| `GET /data/drift` | Offline PSI drift report + data quality summary |
| `GET /scenarios` | List built-in and imported scenarios |
| `POST /scenarios/import` | Safely upload & profile a scenario file into `data/imports/` |
| `POST /scenarios/{id}/confirm` | Confirm schema mapping for a draft scenario |
| `POST /scenarios/{id}/analyse` | Clean, drift-check, predict, compare B0/B2/O3, and export HTML report |
| `POST /mission/upload` | Upload organiser mission file into `data/mission/` |
| `POST /mission/run` | Execute full Mission Day pipeline |
| `GET /reports/{report_id}` | Serve printable HTML report |

---

## 11. Web Dashboard Features (`web/src/App.tsx`)

Offline-first React 18 + TypeScript + Vite light-themed UI (zero external CDNs/fonts) with full dev proxying configured in [vite.config.ts](file:///c:/Users/Kalai/Harbingers/theharbingers/web/vite.config.ts):

1. **Live Predict *(Default Landing Tab)***
   - **Ignition Risk Studio:** 8 interactive sliders (temperature, humidity, wind speed, fuel moisture, NDVI, slope, distance to road, population) → live probability gauge, risk tier pill, decision verdict, confidence, and signed factor-impact bars.
   - **Spread Forecast Studio:** wind speed, wind direction, fuel moisture sliders → `+1h / +3h / +6h` tabs, layer switcher (`ML Prob` / `Physics` / `Uncertainty`), heatmap canvas, and U-Net vs. Physics burned-area comparison.
2. **Simulate**
   - Strategy selector (`B0`, `B2`, `O1`, `O2`, `O3`), seed selector (`42`, `100`, `777`, `2026`), speed control (`Slow` / `Normal` / `Fast`), Play/Pause/Prev/Next/Reset controls.
   - Elevation-shaded terrain canvas with **live unit markers** (crew/air circles, bulldozer squares).
   - Inline SVG **Burned vs. Active Fire** progression chart synced to the current timeline step.
3. **Scorecard (Dual Eval)**
   - Toggle between `Both`, `Accuracy Eval`, and `Scenario Eval`.
   - Accuracy tables for Ignition (3 models) & Spread (horizon tabs `+1h/+3h/+6h`), plus Global Feature Importance bars.
   - Scenario tables for 5-strategy paired benchmark (95% CIs, containment %, drops, % vs B0), 6-perturbation Robustness Matrix, and Fleet Size Pareto chart.
4. **What-If**
   - Wind speed, wind direction, and fuel moisture sliders → ensemble burn-risk heatmap overlaid with **planned dozer firebreak cells** and a live **Unit Dispatch Explanations** table.
5. **Data & Drift**
   - Per-feature PSI drift table comparing baseline vs. current mean with status badges and expandable raw JSON.
6. **Import**
   - Drag-and-drop scenario uploader (`CSV`/`TSV`/`JSON`/`NPY`/`NPZ`/etc.), schema mapping confirmation table, full analysis trigger, risk heatmap, B0/B2/O3 comparison table, and link to printable HTML report.

---

## 12. Repository Structure

```text
theharbingers/
├── configs/
│   ├── agents.yaml               # Unit types & starter fleet
│   ├── data.yaml                 # Grid & cleaning configuration
│   ├── metrics.yaml              # Evaluation configuration
│   ├── models.yaml               # PyTorch model hyperparameters
│   ├── optimiser.yaml            # Assignment & look-ahead settings
│   ├── sim.yaml                  # Single source of truth physics config
│   ├── missions/mission_day.yaml
│   └── scenarios/foreign_api_demo.yaml
├── data/
│   ├── 01_raw/                   # Organiser core datasets
│   ├── 05_hour12_dropzone/       # Hour-12 surprise dropzone
│   ├── mission/                  # Rehearsal & mission uploads
│   ├── processed/synthetic/      # Generated NPZ training sets
│   └── reference/scott_burgan_40.csv
├── reports/                      # Checkpoints (.pt), metrics (.json/.csv), HTML reports
├── scripts/                      # Thin CLI entry points (generate, train, eval, benchmark, mission)
├── src/fireline/
│   ├── agents/                   # AgentUnit state, capacity, cooldown
│   ├── api/                      # FastAPI app & Pydantic schemas
│   ├── data/                     # Loaders, synthetic & cleaning adapters
│   ├── evaluation/               # Benchmark, robustness, bootstrap CI, Wilcoxon
│   ├── mission/                  # Mission Day adapter & runner
│   ├── models/                   # IgnitionMLP, ResidualSpreadUNet, train, calibrate, evaluate, predict, registry
│   ├── monitoring/               # PSI drift detector
│   ├── optimisation/             # Strategies (B0-O3), Hungarian assignment, look-ahead, firebreaks
│   ├── scenarios/                # Upload safety, scenario importer, library, HTML exporter
│   ├── simulation/               # FireSim physics engine, grid, weather
│   └── viz/                      # Optional local dashboard helper
├── tests/                        # 30 pytest unit & API smoke tests
└── web/                          # React + TypeScript + Vite frontend
```

---

## 13. How to Run, Train, Evaluate & Test

### 1. Install Dependencies
```bash
uv sync --extra ml --extra dev
cd web && npm install
```

### 2. Generate Datasets & Retrain PyTorch Models
```bash
uv run python scripts/generate_synthetic.py --episodes 360 --seed 42
uv run python scripts/train_ignition.py --config configs/models.yaml
uv run python scripts/train_spread.py --config configs/models.yaml --epochs 24
uv run python scripts/eval_models.py
```

### 3. Run Scenario Benchmark
```bash
uv run python scripts/run_benchmark.py --strategies B0,B2,O1,O2,O3 --n-seeds 12 --max-steps 36
```

### 4. Run Automated Tests & Frontend Build
```bash
uv run pytest
cd web && npm run build
```

### 5. Run the Website Locally
Terminal 1 — FastAPI Backend:
```bash
uv run uvicorn fireline.api.app:app --host 127.0.0.1 --port 8000
```
Terminal 2 — Vite Frontend:
```bash
cd web && npm run dev -- --host 127.0.0.1 --port 5173
```
Open `http://127.0.0.1:5173/`.

### 6. Offline Docker Deployment
```bash
docker compose -f docker/docker-compose.yml up --build
```

---

## 14. Known Assumptions & Limitations

1. **Synthetic Holdout Metrics:** Current model accuracy (`88.51%` ignition, `96.39%` 6h spread pixel accuracy) is measured on held-out **synthetic** datasets (`is_synthetic_holdout: true`) until real organiser or historical raster data (e.g., WildfireSpreadTS / Next Day Wildfire Spread) is ingested.
2. **Cellular Automata Physics:** `FireSim` uses a Rothermel-inspired elliptical CA kernel rather than a full coupled fire-atmosphere CFD solver.
3. **Unit Movement:** Units currently travel via straight-line Euclidean distance with off-road speed proxies and cannot enter burning cells; full road-network routing is a planned extension.
4. **Compute Budget for Look-Ahead Benchmarks:** `O2`/`O3` run forward rollouts during planning, making CPU-based `100`-seed benchmarks slower than `B0`/`B2`/`O1`; the committed 5-strategy paired benchmark uses `n_seeds = 12`.
