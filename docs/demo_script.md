# Fireline — 3-Minute Demo Script (Ooty Hacks 2026)

## Pre-demo check (offline)

1. Confirm Wi-Fi / internet is off (shows the offline guarantee honestly).
2. Start backend: `uv run uvicorn fireline.api.app:app --port 8000`
3. Open `http://localhost:8000` (built UI) or `http://localhost:5173` (Vite dev).
4. Point out the green **`OFFLINE OK`** badge in the top-right corner.

## Walkthrough

1. **Mission Day (0:00–1:00):** Drop `data/mission/rehearsal_organizer_drop.csv`.
   Show automatic fuzzy schema mapping (`ELEV_FT → elevation [ft]`,
   `WSPD_KMH → wind_speed [km/h]`, `wind_towards → wind_dir [deg_towards]`,
   `RH_PCT → humidity [%]`). Click **Confirm & Run Mission**.
2. **Data Cleaning & Report (1:00–1:45):** Highlight `5 → 4` rows, `1` duplicate
   removed, `150%` impossible humidity outlier flagged & imputed. Open the
   printable HTML report (`/reports/mission_report`).
3. **Ensemble Uncertainty & Adaptive Replan (1:45–2:30):** Trigger `POST /whatif`
   (or adjust sliders in UI). Show the `+6h` burn probability canvas, P10–P90
   burned area interval, deterministic `config_hash` + `seed`, wind-shift replan
   marker, and dozer firebreak coordinates.
4. **Honest Evaluation & MLflow (2:30–3:00):** Show the paired robustness suite
   (`reports/robustness_results.json`) and local MLflow UI
   (`uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`), calling
   out `is_synthetic_holdout: true`, persistence vs. physics-only vs.
   `ResidualSpreadUNet`, and the honest `B2` vs. `O1/O2/O3` trade-off.
