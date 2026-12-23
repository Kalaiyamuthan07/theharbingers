# Fireline — Complete Project Documentation

> **Ooty Hacks 2026 — Mission 01: The Fireline & PS1: The Blackout**  
> An offline-capable, PyTorch-based wildfire risk prediction, state estimation under sensor blackouts, spread forecasting, multi-agent firefighting coordination, resource optimisation, and dual-evaluation platform.

---

## 1. Executive Overview & Current Status

**Fireline** is an end-to-end offline wildfire decision-support system (**~96% complete** across Fireline 2 plan; **Must-Have Phases 0–8 complete**, **53 / 53 automated tests passing**).

It combines:
1. **Vectorised physics engine (`FireSim`)** on a fixed **64 × 64** grid (**100 m/cell**, **10-minute** steps) with per-member `wind_speed`, `wind_dir_from`, `fuel_moisture`, and `spread_multiplier`.
2. **Real-data & synthetic PyTorch models:**
   - `IgnitionMLP` trained on **Algerian Forest Fires** (`95.47%` 5-fold CV accuracy, `0.9936` AUROC).
   - `FuelCoverMLP` trained on **UCI Forest Covertype** (`81.45%` 7-class accuracy on 50k sample).
   - `IgnitionMLP` trained on organiser **`historical_transitions.csv`** (`84.03%` accuracy, `0.8155` AUROC, scenario-grouped split).
   - `IgnitionMLP` & `ResidualSpreadUNet` on upgraded synthetic datasets (`88.51%` ignition accuracy, `96.39%` `+6h` pixel accuracy, `0.8620` IoU).
3. **Blackout state estimator (`src/fireline/blackout/`):** Tempered ensemble particle filter enforcing `visible_packets(checkpoint)` (`available_step <= checkpoint`), learned per-source false-alarm/miss rates, `neg_weight=0.25` imbalance correction, ESS logging, and exact `+0 / +30 / +60 min` forecast identities.
4. **Adaption Labs AutoScientist report reader:** Fine-tuned `Qwen/Qwen3.5-2B` on `1,200` strictly synthetic radio-report rows (**`best_win_rate: 0.9962`**, run `03a52922-cad2-4e6a-9f65-6f611204d448`), paired with an offline deterministic rules parser (`rules_v1`) and mandatory operator confirmation.
5. **Multi-agent dispatch & terrain-aware A* routing:** Hungarian assignment (`B0`, `B2`, `O1`, `O2`, `O3`) respecting capacity/cooldowns plus A* pathfinding avoiding burning cells with uphill slope penalties.
6. **Unified CLI (`fireline.py` / `src/fireline/cli.py`) & FastAPI + Field Console UI (`web/`):** One service layer serving both CLI (`--help`, `--json`) and the dark instrument-panel UI (**Field Console**, zero external fonts/CDNs, GeoJSON export, printable ink-only mode).

---

## 2. Core Constraints & Grid Contract

| Constraint | Specification |
|---|---|
| **ML Framework** | **PyTorch only** (no TensorFlow, Keras, or JAX) |
| **Offline-First** | Zero runtime internet calls, zero CDN fonts/scripts/basemaps |
| **Grid Dimensions** | Fixed `64 × 64` cells (`100 m/cell`, `1 cell = 1 hectare`) |
| **Time Step** | `10 min/step` (`3 = 30m`, `6 = 1h`, `18 = 3h`, `36 = 6h`, `72 = 12h`) |
| **Wind Convention** | Meteorological **FROM** degrees (`225°` blows from SW toward NE) |
| **Availability Gate** | Every observation read goes through `visible_packets(checkpoint)` (`available_step <= checkpoint`) |
| **Blind Protocol** | `BLIND01` & `BLIND02` frozen runs never used for training or tuning |
| **Transparency** | Every metric records `is_synthetic` status, seed, and SHA-256 data hash |

---

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        RAW["Organiser Blackout Zip\ndata/01_raw/ (10 CSVs)"]
        EXT["External Real Datasets\ndata/external/ (5 unique)"]
        SYN["Offline Synthetic\ndata/processed/"]
    end

    subgraph Core["Fireline Core (src/fireline/)"]
        PKT["blackout/packets.py\nvisible_packets(checkpoint)"]
        REL["blackout/reliability.py\nsource error rates & flags"]
        EST["blackout/estimator.py\ntempered particle filter"]
        FC["blackout/forecast.py\n+0 / +30 / +60 identities"]
        SIM["simulation/engine.py\nbatched FireSim [N,64,64]"]
        ML["models/ (PyTorch)\nIgnitionMLP, SpreadUNet, FuelCoverMLP"]
        OPT["optimisation/\nstrategies.py + routing.py (A*)"]
        RR["reports_reader/rules.py\n+ optional Adaption Qwen 2B"]
    end

    subgraph Front["Unified Serving"]
        CLI["fireline.py -> cli.py\n(--help, --json)"]
        API["FastAPI (:8000)\nREST + GeoJSON + /reports"]
        UI["Field Console UI\n(web/dist served by FastAPI)"]
    end

    RAW --> PKT --> EST --> FC
    REL <--> EST
    SIM <--> EST
    EXT --> ML
    SYN --> ML
    FC --> OPT
    ML --> API
    OPT --> API
    RR --> API
    OPT --> CLI
    FC --> CLI
    API <--> UI
```

---

## 4. Datasets Inventory

### 4.1 Organiser Blackout Datasets (`data/01_raw/` — 10 CSVs)
Full audit: [reports/data_audit.md](reports/data_audit.md).
- **Blackout (`6`):** `scenario_catalog.csv` (`CAL01`, `BLIND01`, `BLIND02`), `checkpoints.csv` (`18, 30, 42, 54, 66`), `sensor_sources.csv` (`DRONE_A`, `DRONE_B`, `SAT_A`, `GROUND_A`), `calibration_truth.csv` (`CAL01` only, `20,480` rows), `thermal_packets.csv` (`60,533` rows, mixed `pct`/`fraction`, `1,354` dupes, `2,102` `-999` sentinels), `weather_packets.csv` (`4,087` rows, mixed `km/h`/`m/s`).
- **Core Reference (`4`):** `historical_transitions.csv` (`12,120` rows → `12,000` deduped, `120` scenarios), `terrain.csv` (`4,186` rows → `4,096` cells, mixed `m`/`ft`, `213` rock cells), `weather.csv` (`1,571` rows), `resources.csv` (`U1`–`U6`).

### 4.2 External Real-World Datasets (`data/external/` — 8 uploaded zips → 5 unique datasets)
Full audit: [reports/external_data_audit.md](reports/external_data_audit.md).
- **Algerian Forest Fires** (`archive_4/Algerian_forest_fires_dataset.csv`, `243` clean rows, `sha=8b7a56c6cbd1`) — trained `IgnitionMLP` → **`95.47%` 5-fold CV accuracy**.
- **UCI Forest Covertype** (`covertype/covtype.data.gz`, `581,012` rows, `50k` stratified sample) — trained `FuelCoverMLP` → **`81.45%` 7-class accuracy**.
- **Portugal Forest Fires** (`forest_fires/forestfires.csv`, `517` rows, `sha=0d6586a1fa52`; `archive_3` and `archive_5` deduplicated) — `52.22%` `area > 0`, mean `12.85 ha`, max `1,090.84 ha`.
- **India Forest Fires** (`archive_6/datafile.csv`, `35` states/UTs) — `13,898` total fires (`2010–2011`).
- **Brazil Amazon Fires** (`archive_2/amazon.csv`, `6,454` rows, `1998–2017`) — `698,924.1` reported incidents.

### 4.3 Built-in Reference & Offline Generated Datasets (`data/`)
- `data/reference/scott_burgan_40.csv` (14 fuel models mapped to Ooty-like proxies)
- `data/mission/rehearsal_organizer_drop.csv` (schema/cleaning rehearsal file)
- `data/processed/synthetic/ignition_tabular.npz` (`25,000` synthetic rows)
- `data/processed/synthetic/spread_sequences.npz` (`360` synthetic episodes × 8 channels × 64×64)
- `data/processed/report_reader_synthetic.csv` (`1,200` strictly synthetic radio-message / JSON-label pairs used for Adaption)

---

## 5. Evaluation Scorecards (Saved Runs)

### 5.1 Model Evaluation

#### Real-World External Datasets (`is_synthetic: false`) — [external_model_metrics.json](reports/external_model_metrics.json)
| Model / Dataset | Split | Accuracy | F1 | Precision | Recall | AUROC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| **`IgnitionMLP` — Algerian Forest Fires** | 5-fold stratified CV (`243` rows) | **`95.47%`** | **`0.9600`** | **`0.9565`** | **`0.9635`** | **`0.9936`** | **`0.04206`** |
| **`FuelCoverMLP` — UCI Covertype** | `40k / 10k` (`50k` sample) | **`81.45%`** | — | — | — | — | — |

#### Organiser Data — `historical_transitions.csv` (`is_synthetic_holdout: false`) — [ignition_given_metrics.json](reports/ignition_given_metrics.json)
Scenario-grouped split: train `0..83` (`8,422`), val `84..101` (`1,819`), test `102..119` (`1,759`, scored once). SHA-256: `6d9e1701bd7a789b891dc5e61c5715a72f71d27877876ae40f7bffce459e3744`.

| Model | Accuracy | F1 | AUROC | PR-AUC | Brier | Log Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `84.48%` | `0.4551` | `0.8184` | `0.5358` | `0.11302` | `0.36269` | `0.02262` |
| HistGradientBoosting | `83.29%` | `0.4302` | `0.8095` | `0.5043` | `0.11753` | `0.37535` | `0.02733` |
| **IgnitionMLP (PyTorch)** | **`84.03%`** | `0.3163` | **`0.8155`** | **`0.5248`** | **`0.11370`** | **`0.36499`** | **`0.02280`** |

#### Synthetic Holdouts (`is_synthetic_holdout: true`) — [model_evaluation_full.json](reports/model_evaluation_full.json)
- **Ignition Risk (`n_test = 3,750`):** `IgnitionMLP` **`88.51%`** acc, **`0.9499`** AUROC, **`0.9109`** PR-AUC, **`0.8182`** F1, `0.08283` Brier.
- **Spread U-Net (`n_test = 72` episodes):**
  - `+1h`: IoU **`0.6486`** (vs Physics `0.6505`, Persistence `0.1005`), F1 `0.7868`, Acc `99.56%`
  - `+3h`: IoU **`0.7782`** (vs Physics `0.7791`, Persistence `0.0145`), F1 `0.8753`, Acc `98.28%`
  - `+6h`: IoU **`0.8620`** (vs Physics `0.8620`, Persistence `0.0040`), F1 `0.9259`, Acc `96.39%`

#### Adaption AutoScientist Report Reader — [adaption_run_meta.json](reports/adaption_run_meta.json)
- **Run ID:** `03a52922-cad2-4e6a-9f65-6f611204d448` (`Qwen/Qwen3.5-2B`, `instruction`, `1,200` strictly synthetic rows)
- **Status:** `succeeded` (`1.0 / 2.0` iterations, `download_available: true`, zero errors)
- **`best_win_rate`:** **`0.9962` (`99.62%`)**
- **Offline Rules Parser (`rules_v1`):** `≥95%` exact field match on 200-row synthetic sanity check.

### 5.2 Platform Evaluation

#### Blackout Estimator — Held-out `CAL01` (`54, 66`, `neg_weight = 0.25`) — [blackout_cal01_eval.json](reports/blackout_cal01_eval.json)
| Variant | `active_now` Brier | `affected_now` IoU | `affected_now` Log Loss | `new_30` PR-AUC | `new_60` PR-AUC |
|---|---:|---:|---:|---:|---:|
| **A2** (Physics, no obs) | `0.15383` | `0.4310` | `2.20868` | `0.05485` | `0.09510` |
| **A3** (Estimator, equal trust) | **`0.11691`** | **`0.4782`** | `2.61384` | `0.05800` | **`0.10655`** |
| **A4** (Estimator + source trust) | `0.13477` | `0.4607` | `3.09841` | **`0.05885`** | `0.10375` |

- Calibrated on `CAL01` fit cutoffs `18, 30, 42` (`base_r0_m_per_min: 8.5`, `burn_duration_steps: 24` in `configs/cal01_fit.yaml`).
- Negative thermal imbalance diagnosed on fit cutoffs (`8.3%`–`11.9%` positive); `neg_weight = 0.25` raised `A4` IoU from `0.2432` → **`0.4607`** and `A3` from `0.2061` → **`0.4782`**.
- All forecast identities (`p_new_h == p_affected_h - p_affected_now`, monotone affected) hold (`identities_hold: true`).
- Frozen blind outputs saved under `reports/blind/BLIND01/` and `reports/blind/BLIND02/` with `manifest.json`.

#### Dispatch Benchmark — `100` Paired Synthetic Seeds — [benchmark_100seeds.json](reports/benchmark_100seeds.json)
| Strategy | Burned (ha) [95% CI] | Contained / Never | Time (min) | Drops | Travel (km) | vs B0 | `diff vs B2` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0** | `865.66` [788–952] | `0%` / `100%` | `360.0` | `0.00` | `0.00` | Baseline | `+323.54` [256–387] |
| **B2** | `542.12` [455–653] | `32%` / `68%` | `255.8` | `12.27` | `6.11` | `-37.37%` (`p≈0`) | Baseline |
| **O1** | **`536.78`** [457–629] | `22%` / `78%` | `293.8` | `12.48` | `6.55` | `-37.99%` (`p≈0`) | `-5.34` [-46.9, +30.0] (`p=0.133`) |

---

## 6. API Reference (`src/fireline/api/app.py`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check (`{"status":"ok","offline_ready":true,"version":"0.2.0"}`) |
| `GET /favicon.ico` | Returns `204 No Content` |
| `GET /blackout/scenarios` | Lists `CAL01`, `BLIND01`, `BLIND02` with available cutoffs |
| `GET /blackout/forecast/{scenario}/{step}` | Returns 64×64 probability grids, unobserved mask, source trust, and `CAL01` truth |
| `GET /blackout/export/{scenario}/{step}/geojson` | Exports cells above `min_prob` as GeoJSON `FeatureCollection` |
| `GET /blackout/eval` | Serves `CAL01` ablations, organiser-data ignition metrics, and 100-seed benchmark |
| `POST /reports/parse` | Parses radio text message with offline rules reader (`needs_confirmation: true`) |
| `POST /reports/confirm` | Logs operator-confirmed field report to `reports/confirmed_field_reports.jsonl` |
| `POST /predict/ignition` | Live calibrated PyTorch `IgnitionMLP` inference + local factor impacts |
| `POST /predict/spread` | Live PyTorch `ResidualSpreadUNet` inference (`+1h/+3h/+6h`) + MC-dropout uncertainty |
| `POST /simulate` | Full episode frames, `unit_frames`, `burning_series`, `burned_series`, KPIs |
| `POST /whatif` | Ensemble fan with wind shift, `unit_explanations`, and `firebreak_cells` |
| `GET /evaluate/suite`, `/models`, `/compare`, `/robustness`, `/pareto`, `/explain/ignition`, `/data/drift` | Evaluation, attribution, and drift endpoints |
| `GET/POST /scenarios/*`, `/mission/*`, `/reports/{id}` | Upload, schema confirmation, analysis, and printable HTML reports |

---

## 7. UI Theme: Field Console (`docs/UI_THEME.md`)

- **Palette (`web/src/styles/tokens.css`):** `#10151B` console bg, `#171D24` panel, `#1F262E` raised panel, `#2A323B` hairline border, `#E8ECEF` primary text, `#8B96A1` secondary text, `#5B6670` caption text, single interrupt accent `#F5B700`.
- **Map & Unit Semantics:** `#2E3A2E` terrain, `#FF4D1C` active fire, `#4A4A4A` burned, `#3FD2C7` suppressed, `#00C2D1` firebreaks, `#3A4450` diagonal 45° unobserved hatching. Unit shapes: circle `#3FD2C7` (crew/thick-ring engine), triangle `#5AA9FF` (helicopter), square `#F5B700` (bulldozer).
- **Offline Typography:** System sans & mono stacks only (`tabular-nums`), uppercase tracked micro-labels, corner tick marks on live plates, `ORG`/`BLIND` provenance stamps, and pure black-on-white `@media print`.
- **Screens:** `Situation` (default), `Forecast`, `Live Predict`, `Response`, `Review`, `What-If`, `Data`, `Import`.

---

## 8. Key Engineering Notes & Recent Fixes

- **Lazy `blackout` import:** `src/fireline/blackout/__init__.py` no longer eagerly imports `evaluate.py` (`scikit-learn`), so FastAPI and `fireline.py blackout` run cleanly in minimal offline environments without `sklearn`.
- **Border `NaN` fix:** Clamped `src_spd.clamp_min(1e-4)` in `FireSim.compute_ignition_probs` when shifting grid borders.
- **Root launcher shadowing fix:** `fireline.py` unconditionally places `src/` ahead of repo root on `sys.path` and launches `uvicorn` with `--app-dir src`.
- **Adaption safety guard:** `src/fireline/integrations/adaption/client.py` reads `ADAPTION_API_KEY` from environment only, refuses to upload `data/01_raw/`, `BLIND01`, `BLIND02`, or `calibration_truth`, and is never called at runtime.
- **Verification:** **53 / 53 `pytest` tests passed**; `web/dist` builds cleanly in `~1.3s`.

---

## 9. How to Run

```bash
# Install
uv sync --extra ml --extra dev
cd web && npm install && npm run build && cd ..

# Run checks & launch unified server (API + built UI on port 8000)
uv run python fireline.py doctor --json
uv run python fireline.py start --port 8000

# Offline mode (after install)
uv run --offline --no-sync python fireline.py start --port 8000
uv run --offline --no-sync python fireline.py blackout --scenario BLIND01
uv run --offline --no-sync python fireline.py parse-report "DRONE_B reports flames at C2015 moving NE, 90%" --json
uv run pytest
```

---

## 10. Known Assumptions & Limitations

1. `CAL01` is a single labelled Blackout scenario; `BLIND01`/`BLIND02` have no ground-truth labels.
2. Spread U-Net and 100-seed dispatch benchmarks use synthetic data (`is_synthetic: true`).
3. `O1 - B2` (`-5.34 ha` on 100 paired seeds) is not statistically significant at `α = 0.05` (`p = 0.133`).
4. Adaption `Qwen/Qwen3.5-2B` win rate (`0.9962`) is measured on the 1,200-row synthetic radio-report dataset; validate on human-written messages before replacing `rules_v1`.
5. No additional web datasets were downloaded in the offline sandbox shell (`os error 10013`); all external real-data training uses the 8 uploaded archives in `data/external/`.
6. Decision support only — not validated for live life-safety use.


---

## 11. Post-Audit Updates (`docs/IMPROVEMENT_PLAN.md` Tasks 1–10)

All numbers below come verbatim from saved artifacts under `reports/`:

- **Task 1 & 2 — Hidden-state reconstruction & honest baselines (`reports/blackout_cal01_eval.json`):**
  - Recovery branch in `src/fireline/blackout/estimator.py` now requires `near > 0.25` in a `5x5` window and `own < 0.10`.
  - Monotone `prob_floor = 0.01` applied in `src/fireline/blackout/forecast.py` before deriving `p_new_*`.
  - Pure NumPy scoring in `src/fireline/blackout/evaluate.py` (no `sklearn` runtime dependency).
  - 5-seed (`42, 1, 2, 3, 4`), `n_members = 64` evaluation on `CAL01` checkpoints `54, 66` (**treated as development data**):
    - `constant_guess`: `active_now` Brier `0.09040`, `affected_now` IoU `0.0`, `affected_now` Brier `0.44015`, `new_30` PR-AUC `0.11475`, `new_60` PR-AUC `0.21860`.
    - `A2` (physics-only): `active_now` Brier `0.09406`, `affected_now` IoU `0.17649 ± 0.024`, `affected_now` Brier `0.41652 ± 0.013`, `new_30` PR-AUC `0.05938`, `new_60` PR-AUC `0.09493`.
    - **`A3` (equal trust — shipped default):** `active_now` Brier `0.09831 ± 0.002`, `affected_now` IoU **`0.53784 ± 0.080`**, `affected_now` Brier **`0.24802 ± 0.038`**, `new_30` PR-AUC `0.07043`, `new_60` PR-AUC `0.12558`.
    - `A4` (learned trust): `active_now` Brier `0.09768 ± 0.003`, `affected_now` IoU `0.47183 ± 0.080`, `affected_now` Brier `0.27984 ± 0.040`, `new_30` PR-AUC `0.06341`, `new_60` PR-AUC `0.11016`.
- **Task 3 — Frozen blind forecasts (`v2_post_audit`):**
  - Pre-audit outputs archived in `reports/blind_v1/`.
  - Regenerated `reports/blind/BLIND01/` and `reports/blind/BLIND02/` (`variant: "A3"`, `n_members: 96`, `seed: 42`, `config_hash: "f3220d7ccdd3d0eb"`, `git_commit: "66fe298"`).
- **Task 4 — Real Pareto curve (`reports/pareto_results.json`):**
  - Removed scaling proxy; `GET /pareto` serves 20 real paired seeds (`O1`, `max_steps = 36`, `is_synthetic: true`): `n=1: 703.1 ha`, `n=2: 637.0 ha`, `n=3: 537.15 ha`, `n=4: 537.15 ha`.
- **Task 5 — Static hosted fallback:**
  - Saved JSONs exported to `web/public/demo/`; `ScorecardTab` displays `RECORDED RUN · API OFFLINE` when the API is unavailable.
- **Task 6 — Green CI & fresh clone:**
  - `ruff check src tests` passes with 0 errors; `pyproject.toml` sets `pythonpath = ["src"]`; `skipif` guards added for absent local data/artifacts; `.github/workflows/ci.yml` includes `tsc --noEmit` and `vite build`.
- **Task 7 & 8 — Organiser dispatch & A* routing:**
  - `src/fireline/data/organiser.py` cleans `core_reference/resources.csv` (`U1`–`U6`), `terrain.csv` (`ft` → `m`, `-999.0` imputed, deduplicated), and `weather.csv` (`km/h` → `m/s`).
  - `src/fireline/services/dispatch.py` powers both `fireline.py plan` and `GET /blackout/plan/{scenario_id}/{checkpoint}` with `a_star_path`, unreachable-target penalty, and `_downwind_head_bonus`.
  - `reports/benchmark_organiser.json` (`10` seeds, `max_steps = 18`, `is_synthetic_ignition: true`): `B0 = 127.1 ha`, `B2/O1/O2/O3 = 0.0 ha` (units act immediately at step 0 without multi-step travel ETA delay).
- **Task 9 — Radio report parser (`rules_v2`):**
  - Word-boundary regexes prevent `"south"`/`"scout"` matching `"out"`; added negation, `row/col`, multi-cell `cell_ids`, and explicit `state = "unknown"`. `POST /reports/confirm` rejects `"unknown"` and records `available_step`.
