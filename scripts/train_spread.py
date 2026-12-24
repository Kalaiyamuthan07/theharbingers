"""Train ResidualSpreadUNet vs. persistence & physics-only baselines and log to MLflow."""

import argparse
import json

from prometheus.models.train import train_and_evaluate_spread


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Prometheus spread surrogate.")
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--data", default="data/processed/synthetic/spread_sequences.npz")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train_and_evaluate_spread(
        data_path=args.data, models_cfg_path=args.config, epochs=args.epochs, seed=args.seed
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
