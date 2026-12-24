# Fireline architecture and API

Results and how to reproduce them are in [README.md](README.md). Methods are in
[docs/methods.md](docs/methods.md) and limits in [docs/limitations.md](docs/limitations.md).

## 1. One service layer

`src/fireline/services/` holds the Blackout forecast and the dispatch planner. The CLI, the API and the
interface all call it, so they cannot disagree. `configs/cal01_fit.yaml` holds the learned kernel and every filter
setting.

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
        EST["blackout/estimator.py\nlearned kernel, localised weights"]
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

## 5. API Reference (`src/fireline/api/app.py`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check (`{"status":"ok","offline_ready":true,"version":"0.2.0"}`) |
| `GET /favicon.ico` | Returns `204 No Content` |
| `GET /blackout/scenarios` | Lists `CAL01`, `BLIND01`, `BLIND02` with available cutoffs |
| `GET /blackout/forecast/{scenario}/{step}` | Returns 64×64 probability grids, unobserved mask, source trust, and `CAL01` truth |
| `GET /blackout/export/{scenario}/{step}/geojson` | Exports cells above `min_prob` as GeoJSON `FeatureCollection` |
| `GET /blackout/plan/{scenario}/{step}` | Dispatch orders with A* paths, reasons and recon targets |
| `GET /blackout/eval` | Serves `CAL01` ablations, organiser-data ignition metrics, and the organiser benchmark |
| `POST /reports/clear` | Withdraws a scenario's confirmed field reports |
| `GET /data/quality` | Packet defects and drift per scenario |
| `POST /reports/parse` | Parses radio text message with offline rules reader (`needs_confirmation: true`) |
| `POST /reports/confirm` | Stores a confirmed report; the next forecast and plan for that scenario include it |
| `POST /predict/ignition` | Live calibrated PyTorch `IgnitionMLP` inference + local factor impacts |
| `POST /predict/spread` | Live PyTorch `ResidualSpreadUNet` inference (`+1h/+3h/+6h`) + MC-dropout uncertainty |
| `POST /simulate` | Organiser-terrain episode: full frames, `unit_frames`, `burning_series`, `burned_series`, KPIs |
| `POST /whatif` | Ensemble fan with wind shift, `unit_explanations`, and `firebreak_cells` |
| `GET /evaluate/suite`, `/models`, `/compare`, `/robustness`, `/pareto`, `/explain/ignition` | Evaluation, attribution, and drift endpoints |
| `GET/POST /scenarios/*`, `/mission/*`, `/reports/{id}` | Upload, schema confirmation, analysis, and printable HTML reports |
