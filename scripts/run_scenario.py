"""Thin CLI entry point for importing and analysing a new Prometheus scenario."""

import argparse
import json

from prometheus.scenarios.importer import import_scenario_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Import and analyse a scenario dataset.")
    parser.add_argument("--input", required=True, help="Path to CSV/TSV/JSON/NPY/NPZ file.")
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--n-ensemble", type=int, default=6)
    args = parser.parse_args()

    result = import_scenario_pipeline(
        source_file=args.input,
        scenario_id=args.scenario_id,
        n_seeds=args.n_seeds,
        n_ensemble=args.n_ensemble,
    )
    print(
        json.dumps(
            {
                "scenario_id": result["scenario_id"],
                "scenario_yaml": result["scenario_yaml"],
                "data_quality": result["data_quality"],
                "drift": result["drift"],
                "prediction": result["prediction"],
                "strategy_kpis": result["strategy_kpis"],
                "exports": result["exports"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
