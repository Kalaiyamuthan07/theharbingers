"""Thin entry point for generating the baseline-vs-optimised scorecard JSON."""

import argparse
from pathlib import Path

from fireline.agents.coordinator import GreedyCoordinator
from fireline.config import DEFAULT_SCENARIO_CONFIG, load_scenario
from fireline.data.synthetic import generate_scenario
from fireline.evaluation.metrics import evaluate_comparison, save_scorecard
from fireline.simulation.grid import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs. greedy_optimised.")
    parser.add_argument("--scenario", default=str(DEFAULT_SCENARIO_CONFIG))
    parser.add_argument("--out", default="data/04_predictions/scorecard_baseline_vs_opt.json")
    args = parser.parse_args()

    cfg = load_scenario(args.scenario)
    landscape = generate_scenario(cfg)
    base_res = run_simulation(landscape, cfg, strategy="baseline")
    opt_res = run_simulation(landscape, cfg, strategy="greedy_optimised", coordinator=GreedyCoordinator())

    scorecard = evaluate_comparison(base_res, opt_res)
    saved = save_scorecard(scorecard, Path(args.out))
    print(f"Saved scorecard -> {saved}")
    print(
        f"Burned area: baseline {scorecard['baseline']['total_burned_area_ha']} ha "
        f"vs optimised {scorecard['optimised']['total_burned_area_ha']} ha "
        f"({scorecard['deltas']['burned_area_reduction_pct']}% reduction)"
    )


if __name__ == "__main__":
    main()
