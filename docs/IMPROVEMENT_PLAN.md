# Fireline: evaluation and improvement plan

Audited: `Kalaiyamuthan07/theharbingers` at `66fe298`, with the organiser CSVs, both problem statements, and https://theharbingers.vercel.app/ (23 December 2026).

## 1. Verdict

The project is broad and the data plumbing is solid. The two things judges will test hardest, **hidden fire reconstruction** and **optimised dispatch**, do not yet work.

Overall: about 4/10. Tasks 1 to 4 matter most.

## Task 1: Fix hidden-state reconstruction (highest priority)
- Cause: in `src/fireline/blackout/estimator.py`, the recovery branch ignites 25% of particles at any confident positive reading, even far from any fire.
- Change: only recover next to fire that some particles already have (`near > 0.25` in a 5×5 window and `own < 0.10`).
- Done when: a test asserts one isolated false positive far from the fire ignites nothing, and affected IoU on fit cutoffs is at least 0.40.

## Task 2: Re-fit, add baselines, report honestly
- Add probability floor (e.g. `p * 0.98 + 0.01`) before deriving `p_new`.
- Re-fit `base_r0`, `burn_duration_steps`, and `neg_weight` after Task 1 using fit cutoffs only.
- Print constant-guess and physics-only baselines beside every variant.
- Report mean and spread over at least 5 seeds.
- Treat 54/66 as development data going forward.
- Fit A4 source reliability on more than cutoff-step packets; ship A4 only if it beats A3 across seeds.
- CAL01 API replay fits reliability only on cutoffs up to the one shown.
- Unify member count across API, evaluation, and CLI.

## Task 3: Regenerate the blind forecasts
- Freeze config after Tasks 1–2, run BLIND01 and BLIND02 once, keep old runs in `reports/blind_v1/`.
- Manifest records commit, config hash, seed, member count; add reproducibility test.

## Task 4: Remove the made-up Pareto curve
- Replace `(n_units / 4) ** 0.72` scaling in `GET /pareto` with real paired simulations for 1–4 units (or delete panel).

## Task 5: Make the hosted site work
- Export saved JSON to `web/public/demo/` with "Recorded run" banner when API is absent (or configure `VITE_API_BASE`).

## Task 6: Green CI and a working fresh clone
- Fix ruff lint errors, mark data/model tests to skip cleanly without local data, write test output to `tmp_path`, fix root `fireline.py` shadowing, fix `tsc --noEmit` (`lib: ES2021`), add `tsc` and `vite build` to CI.

## Task 7: Dispatch on the organiser's data
- Use `resources.csv` (U1–U6), `terrain.csv`, `weather.csv`, and Blackout probabilities in dispatch; show orders before Approve; error on unknown scenarios.

## Task 8: Make optimised dispatch beat the greedy baseline
- Wire `optimisation/routing.py` (A*) into dispatch; target reachable cells ahead of the front; penalise unreachable targets; benchmark B0/B2/O1/O2/O3 on organiser setup.

## Task 9: Radio report parser
- Fix negation, row/col, multiple cells; return `unknown` when unsure; feed confirmed reports into the estimator with event and available steps.

## Task 10: Make documents match the code
- Ensure every claim in README and docs matches saved runs and committed files.

## Task 11: Hardening
- Fix `docker-compose.yml` (`network_mode: "none"` vs port 8000), restrict `/mission/run` path & CORS, fix 390 px horizontal overflow.
