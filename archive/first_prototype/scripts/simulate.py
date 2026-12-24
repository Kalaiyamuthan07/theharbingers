"""Thin entry point for running a single wildfire simulation."""

import argparse

from fireline.agents.coordinator import GreedyCoordinator
from fireline.config import DEFAULT_SCENARIO_CONFIG, load_scenario
from fireline.data.synthetic import generate_scenario
from fireline.evaluation.metrics import compute_run_metrics
from fireline.simulation.grid import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Fireline simulation.")
    parser.add_argument("--scenario", default=str(DEFAULT_SCENARIO_CONFIG))
    parser.add_argument("--strategy", choices=["baseline", "greedy_optimised"], default="greedy_optimised")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_scenario(args.scenario)
    landscape = generate_scenario(cfg)
    coord = GreedyCoordinator() if args.strategy != "baseline" else None
    result = run_simulation(landscape, cfg, strategy=args.strategy, coordinator=coord, steps=args.steps)
    metrics = compute_run_metrics(result)
    print(metrics)


if __name__ == "__main__":
    main()
