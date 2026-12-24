# Fireline 2 build plan

Replaces the earlier build plan. Keep the engine, rebuild the product around it.

## 1. Decisions

| Question | Decision |
|---|---|
| Rewrite from scratch? | No. Keep FireSim, strategies, Hungarian assignment, ingestion and tests. New: estimator, command line, interface, report reader. |
| Existing open model or new one? | Own small models for the fire. One open small language model, fine-tuned, for reading text reports. |
| Website or command line? | One engine with two front ends: a command line, and a local interface opened in the browser from the same install. No hosted website. |
| Adaption? | Build-time only: creates and trains the report reader. Never needed at runtime. |
| 90% accuracy? | Report it, but do not use it as the success measure (section 6). |

## 2. Facts that shape the plan

- The Blackout brief is dated 19 to 20 December 2026. Confirm the real submission date before starting.
- CAL01, BLIND01, BLIND02 and the core datasets are not in the repository notes. Nothing below can be tuned without them.
- Current models are trained on synthetic data only.
- The spread U-Net does not beat the physics baseline (IoU 0.649 vs 0.651 at +1h).
- At +1h, "the fire does not move" already scores 99.13% pixel accuracy.
- O1 vs nearest front rests on 12 seeds with wide, overlapping intervals.
- Spread input channel 7 (synthetic indicator) is always 1.0 in training. Remove it before using real data.

## 3. Product

**One sentence:** Fireline shows what is probably burning, how sure it is, where the fire is likely to go in 30 and 60 minutes, and where to send limited crews, even when reports are missing or wrong.

**Users:** incident commander (decides), operations officer (enters reports, checks sources), planner or trainer (drills, reviews).

### Features

| Priority | Feature |
|---|---|
| Must | Estimate from partial and conflicting reports, with source trust shown |
| Must | 30 and 60 minute forecasts per cell |
| Must | Dispatch plan with a plain reason for each order, approve or edit |
| Must | Comparison against baselines |
| Should | Operator override (confirm a cell, distrust a source) |
| Should | "What changed since the last checkpoint" |
| Should | Text report entry: type a radio message, check the parsed fields, confirm |
| Should | Handover report (printable HTML), CSV and GeoJSON export, audit log |
| Later | Pre-season planning: where to station crews and cut firebreaks |
| Later | Training drills and after-action review |
| Later | Import real terrain for any area |

### Commercial path
Sell it first as a planning and training tool. Live life-safety use needs validation on real fires, and the app must say so until that is done. Candidate users to interview: forest department range teams, fire training institutes, plantation and estate managers. Check licences for every model, dataset and font before selling.

## 4. Architecture

```
files / typed reports
   -> ingest and clean -> quality report
   -> visible_packets(checkpoint)
   -> source trust <-> ensemble estimator (batched FireSim)
   -> forecasts (now, +30, +60)
   -> dispatch planner
   -> one Python service layer
        |-- command line
        |-- FastAPI + built interface (localhost)
```

Both front ends call the same functions, so they cannot disagree.

New code: `src/fireline/blackout/` (`packets`, `reliability`, `estimator`, `forecast`, `evaluate`), `src/fireline/reports_reader/`, `src/fireline/cli.py`.

### Commands
All run as `python fireline.py <command>`.

| Command | Does |
|---|---|
| `setup` | Creates the environment, installs CPU PyTorch |
| `doctor` | Checks Python, files, checkpoints, port; says how to fix failures |
| `demo` | Loads the sample incident and opens the interface |
| `gui` | Opens the interface |
| `import <path>` | Loads and profiles data |
| `blackout --scenario <ID>` | Writes forecasts and a manifest |
| `plan --scenario <ID> --step <n>` | Prints recommended orders with reasons |
| `evaluate` | Runs ablations and strategy benchmarks |
| `train <model>` | Retrains and saves metrics |
| `report <run>` | Exports the handover report |

Every command has `--help`, readable errors and `--json` output, so scripts and agents can use it offline.

## 5. Models

| Job | Method | Trained on | Ship rule |
|---|---|---|---|
| Fire spread | FireSim with fitted parameters | Given data | Always |
| Spread correction | Existing U-Net | Given data plus simulated scenarios | Only if it beats fitted physics on held-out data |
| Hidden state | Particle filter over FireSim | No training | Must beat simple voting |
| Source trust | False alarm and miss counts per source | CAL01 start values, updated live | Must improve on equal trust |
| Ignition risk | Logistic, boosting, MLP | Given data | MLP if as good within noise |
| Unit dispatch | Hungarian on expected value | No training | Must beat nearest front |
| Report reader | Qwen 3.5 0.8B with LoRA | Text rows built with Adaption | Only if it beats a rules parser |

Why not an open wildfire model: public benchmarks such as WildfireSpreadTS predict the next day at 375 m. This mission needs 10-minute steps at 100 m.

Why not reinforcement learning for dispatch: hard to verify and explain in the time available.

## 6. Data, training and targets

### Data
1. **Given data** (mandatory). Audit first: columns, units, ranges, missing values, duplicates, labels, scenario IDs.
2. **Simulated scenarios** (main source of extra data). Vary wind, moisture, terrain, ignition, sensor outages, delays and false reports around the fitted parameters. Start with 2,000 and record the seeds. Always labelled synthetic.
3. **Real layers** (supplementary, later): SRTM elevation, ESA WorldCover, ERA5 weather, NASA FIRMS detections. For terrain import and sanity checks, not for accuracy claims.

### Splits
- Split by scenario or by time, never by random cells or rows.
- Score the held-out test data once. After that, the shipped model may be refit on all labelled data; publish the pre-refit score and say so.
- BLIND01 and BLIND02 are never used for training or tuning.

### Targets
| Area | Measure | Pass condition |
|---|---|---|
| New spread | PR-AUC, Brier | Better than persistence, voting and physics-only |
| Affected area | IoU | Better than the same three |
| Probabilities | Reliability chart, calibration error | Stated probability matches observed rate |
| Ignition | Accuracy, PR-AUC, recall | Accuracy 90% is a goal, not a promise |
| Report reader | Share of fields correct | Goal 90% or more on hand-written test reports |
| Dispatch | Burned area, containment time, drops, km, assets lost | 95% interval of the difference from nearest front excludes zero |

Always show pixel accuracy next to the persistence score. Never raise a score by making synthetic data easier or by testing on training data.

## 7. Adaption integration

Purpose: turn messy field messages ("smoke seen north of the tea factory, moving east") into structured packets on an offline laptop.

1. Simulator produces the true packet (source, cell, time, state, confidence).
2. Code writes a template sentence for it. The label comes from code, not from a model.
3. Adaption rewrites the sentences into varied phrasing, typos and radio shorthand. Add Tamil only if a Tamil reader can check it.
4. Code checks that each rewrite still contains the facts in its label. Spot-check 200 by hand.
5. Train with AutoScientist on `Qwen/Qwen3.5-0.8B` (SFT, at least 1,000 rows), using non-adapted upload so labels stay unchanged.
6. Download the adapter. Run it locally with `transformers` and `peft`.
7. Test on 100 or more reports written by people, never uploaded. Compare: rules parser, base model, adapted model.

Safeguards: output must match a JSON schema; unknown places stay blank; the operator confirms every parsed report before it enters the estimator; typed forms always work without the model. Upload only generated text, never organiser data. Check credit balance and event rules first. The model is an optional install (`setup --with-reader`).

## 8. Blackout design

**Availability gate.** All reads go through `visible_packets(checkpoint)` (`available_step <= checkpoint`). A late packet is used when it arrives and applied at its `event_step`. Test: adding future packets leaves output identical.

**Estimator.**
- 256 members to start, `[N, 64, 64]`, each with its own wind, moisture, spread multiplier and ignition history.
- At each checkpoint replay from step 0, applying visible packets at their event step.
- Weight by each source's false alarm and miss rates. Temper weights, resample below N/2 effective size, log it.
- If a trusted report shows fire no member has, ignite it in a share of members.
- No report is not no fire: blacked-out regions keep or widen uncertainty.

**Source trust.** Compare each source with an estimate built without it. Flag impossible positions, burned cells reported unburned, stuck or out-of-range values, unit or wind convention mismatches, long delays. Show every flag.

**Outputs per cell:** `p_active_now, p_affected_now, p_active_30, p_active_60, p_affected_30, p_affected_60, p_new_30, p_new_60`. 30 minutes is 3 steps, 60 is 6. `p_new_h = p_affected_h - p_affected_now`. Use the organisers' submission template if one exists.

**Validation.** Tune on early CAL01 checkpoints, report on later ones, stress test on simulated outages. One labelled scenario is a small base; say so.

| Variant | Description |
|---|---|
| A0 | Last report carried forward |
| A1 | Majority vote, then physics |
| A2 | Physics with no observations |
| A3 | Estimator, equal trust |
| A4 | Estimator with source trust |

**Blind run.** Freeze code, record the commit, run once, save a manifest (commit, settings, seed, packet IDs).

## 9. Dispatch

- Cell score: chance of new spread in 60 min x asset value x chance a unit arrives in time.
- Keep given unit limits and cooldowns. No ground units in likely burning cells.
- Path-based travel over the grid, slower off road and uphill.
- Benchmark on at least 100 paired seeds: no action, nearest front, Fireline planner, planner with true state. Decide on the estimate, score on the truth.
- If look-ahead still does worse than O1, find the cause or drop it.

## 10. Interface

The map is the product. Its distinctive idea: it shows what is **not** known. Unobserved areas are hatched, stale reports fade.

```
+---------------------------------------------------------------+
| CAL01, step 24        Situation  Forecast  Response  Review   |
+-------------------------------------------+-------------------+
|                                           | What changed      |
|                 map                       |                   |
|   probability, hatching, units, wind      | Orders + reasons  |
|                                           | Approve   Edit    |
+-------------------------------------------+-------------------+
| Sources: Satellite (12 min old)  Drone (lost)  Ground (ok)    |
| Timeline: past ----- now ---- +30 ---- +60          Play      |
+---------------------------------------------------------------+
```

Data import and Settings sit in a menu. First launch offers "Open sample incident" and "Import your data".

| Role | Value |
|---|---|
| Background | `#E9ECEA` |
| Panel | `#FFFFFF` |
| Text | `#17242B` |
| Lines | `#C5CCC9` |
| Actions and water | `#1F5F8B` |
| Fire probability | `#F6E7A1`, `#EE9B2F`, `#C4341C`, `#6E1410` |
| Unobserved | grey diagonal hatch |

- IBM Plex Sans stored locally, tabular figures.
- Flat surfaces divided by thin lines. No card grids, gradients, glows, emoji or sparkle icons.
- Labels or patterns as well as colour.
- Words users know: "Chance of new fire", not "posterior".
- Works at 1280 x 720, keyboard accessible, loading, empty and error states.

**Usability test:** a new user opens the sample, finds the riskiest area and approves a plan in under three minutes unaided.

## 11. Setup

```
python fireline.py setup
python fireline.py doctor
python fireline.py demo
```

- The bootstrap uses only the Python standard library.
- Built interface served by FastAPI, so users need no Node.
- Ship checkpoints and a sample incident.
- First install needs internet. For offline machines ship a tested wheel folder or Docker image.
- Relative paths only. Test on Windows and macOS or Linux, Wi-Fi off after install.

## 12. Order of work

Do not move on until the check passes.

| Phase | Priority | Work | Done when |
|---|---|---|---|
| 0 | Must | Tag repo, run tests, audit data | Audit report exists |
| 1 | Must | Loaders, packets, availability gate | Leakage test passes |
| 2 | Must | Batched FireSim, fit to CAL01 | Matches single-run statistics |
| 3 | Must | Estimator, forecasts | A2 and A4 scored |
| 4 | Must | Freeze, run blind scenarios | Files and manifest saved |
| 5 | Must | Planner, travel, KPIs | Strategy table with intervals |
| 6 | Must | Retrain on given data | Held-out metrics saved |
| 7 | Must | Command line and interface | Sample flow works in both |
| 8 | Must | Setup and documentation | Clean machine test passes |
| 9 | Should | Source trust learning, override, exports | Visible in interface |
| 10 | Should | Report reader with Adaption | Beats rules parser |
| 11 | Later | U-Net retrain, pre-season planning, drills | Only if all above is solid |

Short on time: ship phases 0 to 8. Start Adaption data generation early only if someone is free to own it.

With a team: estimator; data and models (including reader); interface against fixed sample JSON; setup, tests and demo.

## 13. Demo (about five minutes)

1. Wi-Fi off. Open the sample incident.
2. Cut sensor coverage. The map hatches over.
3. A false report arrives. Its source is flagged and trusted less.
4. Type a radio message; confirm the parsed report; the map updates.
5. Show 60 minute new spread. Approve the plan, read one reason.
6. Reveal the truth. Compare with voting and nearest front.
7. State limits: synthetic benchmark, one labelled scenario, not validated on real fires.

## 14. Needed from you

1. Submission date and time.
2. Core datasets, CAL01, BLIND01, BLIND02, data dictionary.
3. Checkpoint list, submission format, scoring metric.
4. Whether Adaption is a sponsor or prize track, and its rules.
5. Team size and the laptop used for the demo.
