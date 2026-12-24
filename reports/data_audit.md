# Data Audit — `data/01_raw/` (PS1: The Blackout — Wind Shift Datasets)

## Summary

Extracted `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` into `data/01_raw/`.  
Total files: **10 CSV files** (6 top-level Blackout files + 4 `core_reference/` files).  
No source files were modified during Phase 0.

---

## 1. File-by-File Inventory

| File | Rows | Cols | Exact Duplicate Rows | Key Identifiers |
|---|---:|---:|---:|---|
| `calibration_truth.csv` | 20,480 | 8 | 0 | `CAL01`, 5 cutoffs × 4,096 cells |
| `checkpoints.csv` | 15 | 5 | 0 | `CAL01`, `BLIND01`, `BLIND02` × 5 cutoffs |
| `scenario_catalog.csv` | 3 | 5 | 0 | `CAL01` (calibration), `BLIND01`/`BLIND02` (blind) |
| `sensor_sources.csv` | 4 | 4 | 0 | `DRONE_A`, `DRONE_B`, `SAT_A`, `GROUND_A` |
| `thermal_packets.csv` | 60,533 | 9 | **1,354** | 3 scenarios, 59,179 unique `packet_id` |
| `weather_packets.csv` | 4,087 | 12 | **171** | 3 scenarios, 3,916 unique `packet_id`, 64 stations |
| `core_reference/historical_transitions.csv` | 12,120 | 7 | **120** | 120 numeric `scenario_id` (`0`–`119`) |
| `core_reference/resources.csv` | 6 | 5 | 0 | `U1`–`U6` firefighting units |
| `core_reference/terrain.csv` | 4,186 | 8 | **90** | 4,096 unique `cell_id` (`C0000`–`C4095`) |
| `core_reference/weather.csv` | 1,571 | 9 | **35** | 64 stations × 24 hours (`0`–`23`) |

---

## 2. Detailed Column, Unit, Range & Quality Audit

### 2.1 `scenario_catalog.csv`
- Columns: `scenario_id`, `split`, `initial_step`, `last_truth_step`, `initial_ignition_cell`
- Values:
  - `CAL01`: `split=calibration`, steps `0..72`, initial ignition `C2015`
  - `BLIND01`: `split=blind`, steps `0..72`, initial ignition `C2015`
  - `BLIND02`: `split=blind`, steps `0..72`, initial ignition `C2015`

### 2.2 `checkpoints.csv`
- Columns: `scenario_id`, `cutoff_step`, `cutoff_minute`, `forecast_horizon_steps_1`, `forecast_horizon_steps_2`
- Cutoffs for all 3 scenarios: steps `18, 30, 42, 54, 66` (`180, 300, 420, 540, 660` min)
- Forecast horizons: `3` steps (`+30 min`) and `6` steps (`+60 min`)

### 2.3 `sensor_sources.csv`
- 4 sources:
  - `DRONE_A` (`mobile infrared`) — gaps and sensor artifacts possible
  - `DRONE_B` (`mobile infrared`) — independent sampler; can conflict with `DRONE_A`
  - `SAT_A` (`remote infrared`) — broad-area sampling, variable latency
  - `GROUND_A` (`fixed heat nodes`) — fixed grid anchors, sparse spatial coverage
- All allow `thermal_units = "fraction or pct"`.

### 2.4 `calibration_truth.csv`
- Columns: `scenario_id`, `cutoff_step`, `cell_id`, `burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`, `burnable`
- Only contains `CAL01` (zero leakage from `BLIND01`/`BLIND02`).
- Zero missing values, zero duplicates. All labels are binary `{0, 1}`.
- Positives per cutoff (out of 4,096 cells; `3,890` burnable):

| `cutoff_step` | `burning_now` | `affected_now` | `new_affected_3` (+30m) | `new_affected_6` (+60m) | `burnable` |
|---:|---:|---:|---:|---:|---:|
| 18 | 94 | 170 | 73 | 172 | 3,890 |
| 30 | 209 | 569 | 127 | 275 | 3,890 |
| 42 | 338 | 1,211 | 229 | 415 | 3,890 |
| 54 | 404 | 2,060 | 226 | 422 | 3,890 |
| 66 | 398 | 2,920 | 242 | 409 | 3,890 |

### 2.5 `thermal_packets.csv`
- Columns: `scenario_id`, `packet_id`, `source_id`, `cell_id`, `event_step`, `available_step`, `thermal_value`, `thermal_unit`, `quality_hint`
- Scenario counts: `CAL01` = 20,193 | `BLIND01` = 20,119 | `BLIND02` = 20,221
- Source counts: `GROUND_A` = 18,938 | `SAT_A` = 13,965 | `DRONE_A` = 13,929 | `DRONE_B` = 13,701
- Mixed units: `fraction` = 32,755 | `pct` = 27,778
- **Data quality issues found:**
  - Exact duplicate rows: **1,354**
  - Missing (`NaN`) `thermal_value`: **1,977**
  - Sentinel `-999.0` in `thermal_value`: **2,102**
  - Out-of-range `pct` values (not in `[0, 100]`, excl. null/`-999`): **511** (max `190.0`)
  - Out-of-range `fraction` values (not in `[0, 1]`, excl. null/`-999`): **555** (max `1.9`)
  - `available_step > 72` (arriving after final truth step): **2,673**
- Latency (`available_step - event_step`): min `0`, median `2.0`, p95 `9.0`, max `12` steps (no negative latencies).
- `quality_hint`: `[0.0, 1.0]`, mean `0.7736`, 0 nulls.
- Unique `cell_id`: 4,031 of 4,096 (**65 cells never receive any thermal packet** across the dataset).

### 2.6 `weather_packets.csv`
- Columns: `scenario_id`, `packet_id`, `station_id`, `event_step`, `available_step`, `x_m`, `y_m`, `wind_speed`, `speed_unit`, `wind_from_deg`, `temp_c`, `humidity_pct`
- Scenario counts: `CAL01` = 1,369 | `BLIND01` = 1,356 | `BLIND02` = 1,362
- Mixed units: `km/h` = 2,063 | `m/s` = 2,024
- **Data quality issues found:**
  - Exact duplicate rows: **171**
  - `wind_speed`: **189** null, **54** sentinel `-999.0`, max `342.0` (unit/outlier anomaly)
  - `wind_from_deg`: **166** null, **58** sentinel `-999.0`, **136** out of `[0, 360)` (up to `721.0°`)
  - `temp_c`: **202** null, **59** sentinel `-999.0` (valid max `33.924°C`)
  - `humidity_pct`: **164** null, **63** sentinel `-999.0`, **97** out of `[0, 100]` (max `145.0%`)
- Latency (`available_step - event_step`): min `0`, median `1.0`, p95 `8.0`, max `12` steps.

### 2.7 `core_reference/terrain.csv`
- Columns: `cell_id`, `x_m`, `y_m`, `elevation`, `elevation_unit`, `fuel_density`, `fuel_moisture`, `land_cover`
- 4,186 rows for 4,096 unique cells (**90 exact duplicates**).
- Mixed units: `elevation_unit` = `m` (4,000) | `ft` (186 — max `7,657.12 ft` ≈ `2,334 m`).
- Land cover: `forest` (1,906), `grass` (1,038), `shrub` (1,029), `rock` (213 — non-burnable).
- **Data quality issues found:**
  - `fuel_density`: sentinel `-999.0` present (min `-999.0`, max `1.0`).
  - `fuel_moisture`: **134** nulls (range `0.08`–`0.40`).

### 2.8 `core_reference/weather.csv`
- Columns: `station_id`, `hour`, `x_m`, `y_m`, `wind_speed`, `speed_unit`, `wind_from_deg`, `temp_c`, `humidity_pct`
- 1,571 rows (**35 exact duplicates**).
- Mixed units: `speed_unit` = `km/h` (815) | `m/s` (756).
- **Data quality issues found:** `wind_speed` has **75** nulls.
- `wind_from_deg` ranges `40.88°`–`146.65°` (no out-of-range values).

### 2.9 `core_reference/historical_transitions.csv`
- Columns: `scenario_id`, `fuel_density`, `moisture`, `slope_deg`, `wind_toward_target_ms`, `distance_m`, `ignited_next_step`
- 12,120 rows (**120 exact duplicates**), 120 unique numeric scenarios (`0`–`119`).
- **Data quality issues found:** `moisture` has **303** nulls.
- Class balance: `ignited_next_step` mean = `0.1969` (~19.7% positive).
- `distance_m`: `{100.0, 141.42}` (cardinal and diagonal 100 m grid neighbors).

### 2.10 `core_reference/resources.csv`
- 6 units (`U1`–`U6`), all starting at known cells (`C0000`, `C0063`, `C4032`, `C4095`, `C0032`, `C2048`):
  - `speed_m_per_min`: `60`–`100 m/min`
  - `capacity_cells`: `6`–`14`
  - `cooldown_min`: `25`–`50 min`

---

## 3. Conflicts with `docs/BUILD_PLAN.md` or Current Code

1. **Fleet mismatch (`configs/agents.yaml` vs `core_reference/resources.csv`):**
   - Current code defines 4 typed units (`C1` crew, `E1` engine, `H1` helicopter, `D1` bulldozer).
   - Organiser `resources.csv` defines **6 uniform units (`U1`–`U6`)** with explicit `speed_m_per_min`, `capacity_cells`, and `cooldown_min` — no unit types, no water refill, and no bulldozer.
2. **Ignition model schema mismatch (`src/prometheus/models/ignition.py` vs `historical_transitions.csv`):**
   - Current synthetic `IgnitionMLP` takes 10 tabular weather/NDVI/road/pop features.
   - Organiser `historical_transitions.csv` is **cell-to-neighbor spread ignition** with 5 physical features (`fuel_density`, `moisture`, `slope_deg`, `wind_toward_target_ms`, `distance_m`) and target `ignited_next_step` across 120 scenarios.
3. **Wind direction convention difference (`historical_transitions.csv` vs `weather_packets.csv`):**
   - `weather_packets.csv` and `weather.csv` use `wind_from_deg` (meteorological FROM).
   - `historical_transitions.csv` uses `wind_toward_target_ms` (projection TOWARD target cell). Must be explicitly documented and kept distinct so signs are never flipped.
4. **Missing `blackout` subpackage & CLI:**
   - `src/prometheus/blackout/` (`packets.py`, `reliability.py`, `estimator.py`, `forecast.py`, `evaluate.py`) and root `prometheus.py` do not exist yet.
5. **Sentinel `-999.0` and mixed units in raw data:**
   - Current `FireSim` assumes clean SI units (`m`, `m/s`, fraction `[0, 1]`, `deg [0, 360)`). Phase 1 loaders **must** deduplicate, convert `ft → m`, `km/h → m/s`, `pct → fraction`, wrap/flag invalid `wind_from_deg`, and mask `-999.0` / out-of-range values as missing/flagged (never silently dropped).
6. **Non-burnable rock cells:**
   - `terrain.csv` has 213 `rock` cells (`burnable == 0` in `calibration_truth.csv` leaves `3,890` burnable of `4,096` — note `4,096 - 206 = 3,890`, slight diff vs duplicate rows in raw `terrain.csv`). Loaders must deduplicate `terrain.csv` by `cell_id` first and mark `rock` cells as `NONFUEL (5)`.
7. **Single-run vs batched `FireSim`:**
   - `FireSim` currently supports `[B, 64, 64]` with shared physics constants; Phase 2 needs per-member `wind_speed`, `wind_dir_from`, `fuel_moisture`, and `spread_multiplier` for ensemble filtering.
8. **Forecast horizon & output schema:**
   - Existing `ResidualSpreadUNet` predicts `+1h, +3h, +6h` burn masks. Blackout requires `+30 min` (3 steps) and `+60 min` (6 steps) with `p_active_now, p_affected_now, p_active_30, p_active_60, p_affected_30, p_affected_60, p_new_30, p_new_60`.
9. **No negative/impossible latencies, but `available_step > 72` exists:**
   - 2,673 thermal packets have `available_step > 72`; our `visible_packets(checkpoint)` gate must strictly enforce `available_step <= checkpoint` (cutoff max is `66`).
10. **Unclear item to confirm before Phase 1:**
    - `cell_id` format is `C0000`–`C4095`. Confirming mapping `row = idx // 64, col = idx % 64` (standard row-major; matches `x_m = col * 100`, `y_m = row * 100` in `terrain.csv` — we will verify against `x_m`/`y_m` in Phase 1 loader tests).
