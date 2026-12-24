---
name: wildfire-sim
description: >
  Use this skill for any work inside the Prometheus project — autonomous wildfire
  simulation, prediction, multi-agent firefighting coordination, resource
  optimisation, visualisation, or evaluation. Trigger on requests to add/modify
  simulation physics, train or run the PyTorch predictive model, write agent
  dispatch/coordination logic, build the dashboard, add datasets or adapters,
  write tests, or prep the hour-12 adaptation path. Covers src/prometheus/**,
  scripts/**, config/**, data/**, tests/**.
---

# Wildfire Simulation & Containment — Agent Skill

## Goal

Build and extend **Prometheus**: an offline-capable, PyTorch-based platform that
models wildfire ignition and spread on a 64×64 grid (100 m/cell, 10-minute
steps), predicts risk and propagation, coordinates multiple firefighting
units under capacity/cooldown constraints, optimises resource allocation, and
quantitatively compares an optimised strategy against a baseline on burned
area, containment time, and resource consumption. Every change should keep the
system runnable with zero internet access at demo time.

## Hard constraints — never violate these

1. **PyTorch only.** Never introduce TensorFlow, Keras, or JAX.
2. **Offline-first.** Simulation, agents, optimisation, and dashboard run with zero network calls.
3. **Grid contract is fixed.** 64×64 cells, 100 m/cell, 10-minute steps.
4. **src layout.** Real logic lives in `src/prometheus/<subpackage>/`; `scripts/` stays thin.
5. **Dataset-agnostic ingestion.** Implement `DatasetAdapter` in `src/prometheus/data/loaders.py`.
6. **Every metric/scenario result is loggable** to `data/04_predictions/` via `src/prometheus/evaluation/metrics.py`.

See `references/domain-notes.md` for units, tensor schema, spread equations, and evaluation parameters.
