"""Thin CLI entry point for the 12th-hour organizer mission pipeline."""

import argparse
import json

from prometheus.mission.runner import run_mission_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prometheus mission-day pipeline.")
    parser.add_argument("--input", required=True, help="Path to organizer CSV/NPZ/NPY file.")
    parser.add_argument("--mission-id", default="mission_day_rehearsal")
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--n-ensemble", type=int, default=8)
    args = parser.parse_args()

    result = run_mission_pipeline(
        source_file=args.input,
        mission_id=args.mission_id,
        n_seeds=args.n_seeds,
        n_ensemble=args.n_ensemble,
    )
    print(
        json.dumps(
            {
                "mission_id": result["mission_id"],
                "data_quality": result["data_quality"],
                "prediction": result["prediction"],
                "strategy_kpis": result["strategy_kpis"],
                "exports": result["exports"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
