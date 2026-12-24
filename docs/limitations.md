# Limitations

1. **One labelled Blackout scenario.** All reconstruction scores come from CAL01. Steps 54 and 66 are not
   used for fitting but were inspected during development, so they are not a pristine test set.
2. **Blind forecasts are unscored.** BLIND01 and BLIND02 have no labels.
3. **The spread kernel is a per-neighbour logistic law.** It has no spotting, crown fire or
   fire-driven wind. One scale factor corrects its overall speed on CAL01.
4. **Wind is one value per step.** It is the median of recent station packets, so real spatial variation is
   lost, and it lags a sudden shift by up to six steps.
5. **Forecasts hold the wind constant** for the next 60 minutes. A shift inside that window is not predicted.
6. **The dispatch benchmark uses generated ignitions** on organiser terrain, weather and units. Crews treat
   one cell per action and move in straight lines there; the live planner uses A* routes.
7. **O4 depends on the setting.** It wins clearly on organiser terrain with six crews, but lost to the
   nearest-crew rule in most conditions of the older synthetic world. `reports/benchmark_hidden_fire.json` shows how much is lost when
   crews see only the estimate. That test uses one spread law for both the fire and the filter.
8. **Route safety is a forecast, not a guarantee.** It covers the way in, not escape after a sudden wind shift,
   and the 25% limit is our choice. The simulated benchmarks do not apply it.
9. **Field reports use an assumed 5% error rate** (`configs/cal01_fit.yaml`), because no labelled reports exist.
   A report far from any estimated fire has little effect.
10. **The U-Net, the weather-based ignition model, and the robustness and fleet-size tables use synthetic data.**
   They are labelled that way.
11. **Decision support only.** Not validated for life-safety use.
