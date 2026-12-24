"""Generate bulk synthetic fire sequences and ignition records from FireSim."""

import argparse

from prometheus.models.train import generate_synthetic_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Prometheus datasets.")
    parser.add_argument("--config", default="configs/sim.yaml")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = generate_synthetic_datasets(
        n_episodes=args.episodes, seed=args.seed, sim_cfg_path=args.config
    )
    print(f"Generated synthetic datasets: {paths}")


if __name__ == "__main__":
    main()
