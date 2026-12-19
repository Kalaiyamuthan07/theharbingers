"""Thin entry point for running the N=100 paired-seed Fireline benchmark."""

import argparse
import json

from fireline.evaluation.benchmark import run_paired_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired multi-seed benchmark.")
    parser.add_argument("--config", default="configs/metrics.yaml")
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=36)
    args = parser.parse_args()

    res = run_paired_benchmark(n_seeds=args.n_seeds, max_steps=args.max_steps)
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
