# Fireline — User Guide

## Quick start (offline)

```bash
uv sync --extra dev
uv run pytest
uv run uvicorn fireline.api.app:app --port 8000
```

Frontend (optional dev server):

```bash
cd web
npm install
npm run dev
```

## Importing a new scenario (UI or CLI)

1. Open the **Scenario Import** page (`http://localhost:5173` or `http://localhost:8000`).
2. Drag and drop any `.csv`, `.tsv`, `.json`, `.npy`, or `.npz` file (max 25 MB).
3. Review the automatic schema/unit mapping table and any rows flagged **Confirm**.
4. Click **Confirm & Analyse Scenario** to run cleaning, PSI drift check, `+6h`
   ensemble prediction, paired `B0 / B2 / O3` comparison, and export the printable
   HTML report.

Or via CLI:

```bash
uv run python scripts/run_scenario.py --input data/mission/rehearsal_organizer_drop.csv
```

## Viewing MLflow experiments offline

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```
