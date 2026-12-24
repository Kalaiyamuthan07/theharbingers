# Prometheus agent rules

Read `README.md`, `docs/methods.md` and `docs/limitations.md` before any task.

## Project
Offline wildfire simulation and decision support. Grid 64 x 64, 100 m cells, 10 minute steps. Wind direction is the direction the wind comes FROM.

## Hard rules
- PyTorch for ML. No TensorFlow, Keras or JAX.
- No runtime calls to the internet. No CDN fonts, scripts or map tiles.
- Adaption is used only when building the report reader. Never upload organiser data or keys. Ask before any paid run.
- The command line and the interface call the same service layer. No logic lives only in one of them.
- A parsed text report enters the estimator only after the operator confirms it.
- Extend the existing code in `src/prometheus/`. Do not rewrite working modules without saying why first.
- All observation reads go through `visible_packets(checkpoint)` (`available_step <= checkpoint`).
- Never train or tune on test, BLIND01 or BLIND02 data.
- Never invent data, metrics or results. Every number shown in the UI or docs comes from a saved run.
- Never hardcode physics constants or unit limits. Use `configs/`.
- Seed every random process.
- Label synthetic results as synthetic.

## How to work
- Before a large change, list the files you will change and wait for approval.
- If a data column, unit or format is unclear, ask. Do not guess.
- Add tests with each change. Run `pytest` before saying a task is done.
- Report what failed or was skipped.
- Use relative paths. Code must run on Windows, macOS and Linux.

## Interface
- Follow `docs/UI_THEME.md`.
- Plain words and sentence case.
- No gradients, glass effects, glows, emoji, sparkle icons or identical card grids.
- Every screen needs loading, empty and error states. Errors say how to fix the problem.
- Keyboard accessible, visible focus, works at 1280 x 720.
