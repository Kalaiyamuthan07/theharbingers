# Fireline Progress Log

Latest full offline verification: **25 passed, 1 warning in 31.28s** (`ruff` clean on all new modules).

100-seed paired benchmark (`reports/benchmark_100seeds.json` & `.csv`, `36` steps):
- **B0 (none):** `847.86 ha` `[770.71, 933.76]`, contained `0%`
- **B2 (greedy):** `530.09 ha` `[445.30, 639.33]` (`-37.48%` vs B0, `p=0.0`), `12.27` drops, contained `32%`
- **O1 (Hungarian):** `617.81 ha` `[524.36, 723.52]` (`-27.13%` vs B0, `p=0.0`), `9.48` drops, contained `21%`

| Prompt | Status | Key Deliverables & Measured Results |
|---|---|---|
| 1. Scaffold, physics, viewer | Done | Full `project.md` section 5 layout, `configs/*.yaml`, `FireSim` vectorised PyTorch CA (`64x64`, `100 m`, `10 min`), `tests/test_physics_sanity.py` (wind, slope, moisture/extinction, nonfuel, isotropy), `tests/test_determinism.py` (byte-identical seeded outputs). |
| 2. Units, strategies, benchmark | Done | `src/fireline/agents/units.py` (`IDLE/MOVING/ACTING/COOLDOWN/REFILL`), `B0/B2/O1`, `tests/test_units.py`, `tests/test_assignment.py`. |
| 3. Reference & download guides | Done | Committed `data/reference/scott_burgan_40.csv` subset, `docs/manual_downloads.md`. |
| 4. Data cleaning pipeline | Done | `ingest.py`, `schema.py`, `clean.py`, `validate.py`, `grid.py`, `tests/test_units.py`, `tests/test_cleaning.py` (fake organizer CSV with renamed columns, mixed units, outliers, duplicates). |
| 5. Synthetic data generator | Done | `scripts/generate_synthetic.py` -> `data/processed/synthetic/{spread_sequences,ignition_tabular}.npz` (`is_synthetic=True`). |
| 6. PyTorch models & MLflow | Done | Logged to `sqlite:///mlruns/mlflow.db`: Ignition `LogisticRegression` (AUROC `0.8027`, Brier `0.18116`) vs `IgnitionMLP` (`0.7957`, Brier `0.18387`, `T=0.8973`). Spread `+6h`: Persistence IoU `0.0043` vs Physics-only MC `0.8420` vs `ResidualSpreadUNet` `0.8405` (Brier `0.02773`). |
| 7. O2/O3 & robustness | Done | `lookahead.py`, `firebreak.py`, `strategies.py`, `robustness.py` (6 perturbations x 8 paired seeds = 240 episodes). `O3` beats `O2` across all 6 perturbations; `O1` uses fewest drops (`8.12`); `B2` currently leads on raw burned area (`674.38 ha` nominal vs `O3` `830.88 ha`). |
| 8. Scenario Import & finetune | Done | `src/fireline/scenarios/*`, `/scenarios*` API routes with upload safety limits, `ScenarioImport.tsx`, `tests/test_scenario_import.py`, and `scripts/finetune.py` frozen-backbone hook (`champion_brier_1h: 0.00295`, `finetuned_brier_1h: 0.00295`, `promoted: false`). |
| 9. Adaption stub (optional) | Done | `src/fireline/integrations/adaption/client.py` gated by `ADAPTION_ENABLED=false` (zero network calls). |
| 10. Standout features & docs | Done | `/whatif` (ensemble CI, wind-shift replan marker, firebreak overlay, explanations, SHA-256 `config_hash`), `/pareto`, `/explain/ignition`, `/data/drift`, plus `docs/{methods,assumptions,limitations,demo_script,user_guide}.md`. |
