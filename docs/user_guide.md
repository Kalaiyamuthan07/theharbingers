# User guide

## Start

```bash
uv sync --extra ml --extra dev
cd web && npm ci && npm run build && cd ..
uv run python prometheus.py start
```

Open `http://127.0.0.1:8000`.

## The tabs

| Tab | Use it to |
|---|---|
| Situation | See where fire probably is now, which sensors are faulty, the wind and the crew orders |
| Forecast | See the chance of new fire in the next 30 and 60 minutes |
| Live Predict | Try the ignition and spread models (trained on synthetic data) |
| Response | Watch a simulated fire being fought with each strategy |
| Review | Compare accuracy and dispatch results |
| What-If | Change wind and moisture and see the effect |
| Data | See every defect found in the sensor feeds |
| Import | Load your own scenario file |

## Add a radio report

1. On **Situation**, type a message such as `Ranger confirms flames at C2210, 90%` and choose **Parse message**.
2. Check the cell and state, then choose **Confirm and update map**.
3. To undo it, choose **Withdraw reports**.

## Commands

| Command | Does |
|---|---|
| `prometheus.py doctor` | Lists anything missing and how to fix it |
| `prometheus.py blackout --scenario BLIND01` | Writes forecasts for every checkpoint |
| `prometheus.py plan --scenario BLIND02 --step 30` | Prints crew orders with reasons |
| `prometheus.py evaluate --run` | Recomputes the accuracy table |
| `prometheus.py data-report` | Recounts sensor defects and drift |

Run each with `uv run python` in front. Add `--json` for machine-readable output.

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
