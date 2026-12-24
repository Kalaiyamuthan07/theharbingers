# Fireline

Fireline shows what is probably burning, how sure it is, where fire is likely to go in the next 30 and 60
minutes, and where to send six crews, even when sensors are missing, late or wrong. It runs fully offline.

Built for Ooty Hacks 2026, Mission 01 (The Fireline) and the 12th-hour mission (The Blackout).

| Result | Fireline | Comparison |
|---|---:|---:|
| Burned area found (IoU, CAL01 steps 54 and 66) | **0.87** | 0.22 with formula physics and no sensors |
| New fire within 60 min (PR-AUC) | **0.45** | 0.10 by chance |
| Area lost, 100 simulated fires | **90 ha** | 391 ha sending each crew to the nearest flames |
| Fires contained within 5 hours | **97%** | 7% |

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Node 20 or later. PyTorch is CPU-only, so no GPU is required.

```bash
uv sync --extra ml --extra dev
cd web && npm ci && npm run build && cd ..
uv run python fireline.py start          # http://127.0.0.1:8000
```

Trained models and frozen forecasts are in the repository. Extract the organiser zip into `data/01_raw/` for
live CAL01 replay, dispatch plans and field reports. `uv run python fireline.py doctor` lists anything missing.
[docs/demo_script.md](docs/demo_script.md) is a three-minute tour.

## How each judging criterion is met

| Criterion | What we do | Evidence |
|---|---|---|
| Data quality and preprocessing | Unit conversion, duplicates, -999 and impossible values, late packets, per-source flags, drift | Data tab, `reports/data_quality.json`, `blackout/packets.py` |
| Predictive model performance | Learned spread kernel, particle filter, ablation against five baselines | `reports/blackout_cal01_eval.json` |
| Simulation accuracy and consistency | Spread law fitted to organiser transitions; tests for wind, slope, moisture and determinism | `simulation/engine.py`, `tests/test_physics_sanity.py` |
| Allocation and coordination | Hungarian assignment, A* routes, capacity and cooldown, reasons for each order | `services/dispatch.py`, `optimisation/strategies.py` |
| Burned area and containment time | 100 paired seeds with confidence intervals | `reports/benchmark_organiser.json` |
| Resource use and travel | Drops and kilometres for every strategy | Same file |
| Adaptability | 120° wind shift and wrong-model stress tests | Same file, `conditions` |
| Functional implementation | One service layer behind the CLI, API and interface | `fireline.py`, `src/fireline/api/`, `web/` |

Blackout objectives: reconstruction and 30/60-minute forecasts for every blind checkpoint are in
`reports/blind/` as CSV and NPZ, one row per cell. Every read passes through `visible_packets(checkpoint)`, so
a packet is used only once it has arrived.

## Results

### Hidden fire state and forecast

CAL01 steps 54 and 66, 5 seeds, 256 simulated fires each. Each row adds one idea.

| Variant | Affected IoU | Affected Brier | Active PR-AUC | New +30 PR-AUC | New +60 PR-AUC |
|---|---:|---:|---:|---:|---:|
| Constant guess | 0.000 | 0.440 | 0.098 | 0.057 | 0.101 |
| A1 Formula physics, no sensors | 0.221 | 0.376 | 0.144 | 0.071 | 0.117 |
| A2 Learned kernel, no sensors | 0.765 | 0.101 | 0.291 | 0.185 | 0.319 |
| A3 + sensors, equal trust | 0.857 | 0.067 | 0.363 | 0.212 | 0.391 |
| A4 + learned source trust | 0.867 | 0.062 | 0.393 | 0.232 | 0.429 |
| **A5 + localised weights** | **0.871** | **0.059** | **0.432** | **0.245** | **0.448** |

The biggest gain comes from replacing a hand-written spread formula with a law learned from the organisers'
`historical_transitions.csv`. Settings were chosen on steps 18, 30 and 42 only. Steps 54 and 66 were not used for
fitting, but we did look at them during development, so read them as development results.

### Dispatch

100 paired fires on organiser terrain, weather and crews U1–U6. Crews start 40 minutes late and must drive.
Area lost includes cells that burned and were then put out. Uncontained fires count as 300 minutes.

| Strategy | Area lost, ha (95% CI) | Contained | Time, min | Drops | Travel, km | Fires worse than B2 |
|---|---:|---:|---:|---:|---:|---:|
| B0 no action | 549 (531–569) | 0% | 300 | 0 | 0.0 | 100 |
| B2 nearest crew | 391 (361–418) | 7% | 293 | 76 | 31.8 | — |
| O1 risk-weighted | 277 (248–308) | 24% | 275 | 68 | 33.3 | 13 |
| O2 look-ahead | 290 (257–322) | 25% | 277 | 69 | 34.1 | 15 |
| **O4 spread-cutting** | **90** (83–96) | 97% | 198 | 37 | 30.7 | 0 |

O4 sends crews to the burning cells that would light the most new fire before burning out. It was designed on
seeds 5000–5059 and measured on seeds 2000–2099.

| Stress test | B2 | O1 | O4 |
|---|---:|---:|---:|
| Wind turns 120° after crews commit | 360 ha | 284 ha | **93 ha** |
| Crews plan with the wrong fire model | 391 ha | 277 ha | **103 ha** |

Crews available (O4): 1 → 453 ha, 2 → 373 ha, 3 → 281 ha, 4 → 146 ha, 5 → 113 ha, 6 → 90 ha.

**Where O4 does not help:** in our older synthetic test world, with random terrain, a smaller mixed fleet and the
formula fire model, O4 lost more area than B2 in 5 of 6 conditions (`reports/robustness_results.json`).
In this benchmark crews also see the true fire, not the Blackout estimate.

### Next-step ignition on organiser data

1,759 rows from scenarios never seen in training.

| Model | F1 | AUROC | PR-AUC | Brier |
|---|---:|---:|---:|---:|
| logistic regression | 0.522 | 0.818 | 0.536 | 0.1130 |
| hist gradient boosting | 0.490 | 0.809 | 0.504 | 0.1175 |
| pytorch ignition mlp | 0.519 | 0.816 | 0.525 | 0.1137 |

Plain logistic regression is best on every column, which is why the spread kernel is logistic too.

### Synthetic and external results

The spread U-Net (synthetic data) matches but does not beat its physics input at +6 h (IoU 0.864 against
0.864). External results on Algerian fires and UCI Covertype are in
`reports/external_model_metrics.json`. The optional Adaption report reader scored a 99.62% win rate on synthetic
messages; the app uses the offline rules parser instead.

## Reproduce every number

```bash
uv run python scripts/train_ignition_given.py       # ignition table
uv run python scripts/calibrate_cal01.py            # learn the kernel, tune on steps 18, 30, 42
uv run python fireline.py evaluate --run            # ablation table
uv run python fireline.py blackout --scenario BLIND01
uv run python fireline.py blackout --scenario BLIND02
uv run python scripts/benchmark_organiser.py        # dispatch, stress tests and fleet curve
uv run python fireline.py data-report               # data quality and drift
uv run python scripts/export_demo.py                # recorded copy for static hosting
uv run ruff check src tests && uv run pytest
```

Seeds are fixed. Each blind run has a manifest with its config hash, seed, settings and packet counts.

## Read more

[Methods](docs/methods.md) · [Limitations](docs/limitations.md) · [User guide](docs/user_guide.md) ·
[Architecture and API](PROJECT_DOCUMENTATION.md)

Decision support only. Not validated for life-safety use.
