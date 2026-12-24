"""Thin entry point for running the N=100 paired-seed Prometheus benchmark."""

import argparse
import json

from prometheus.evaluation.benchmark import run_paired_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired multi-seed benchmark.")
    parser.add_argument("--config", default="configs/metrics.yaml")
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=36)
    parser.add_argument("--strategies", default="B0,B2,O1,O2,O3")
    args = parser.parse_args()

    strats = tuple(s.strip().upper() for s in args.strategies.split(",") if s.strip())
    res = run_paired_benchmark(strategies=strats, n_seeds=args.n_seeds, max_steps=args.max_steps)
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
