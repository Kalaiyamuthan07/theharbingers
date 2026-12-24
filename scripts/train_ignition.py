"""Train the PyTorch IgnitionMLP vs. Logistic Regression baseline and log to MLflow."""

import argparse
import json

from prometheus.models.train import train_and_evaluate_ignition


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Prometheus ignition model.")
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--data", default="data/processed/synthetic/ignition_tabular.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train_and_evaluate_ignition(
        data_path=args.data, models_cfg_path=args.config, seed=args.seed
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
