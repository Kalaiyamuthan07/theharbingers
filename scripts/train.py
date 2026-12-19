"""Thin entry point for training the PyTorch FireUNet model."""

from pathlib import Path

from fireline.config import DEFAULT_SCENARIO_CONFIG, load_scenario
from fireline.predictive.train import train_model


def main() -> None:
    cfg = load_scenario(DEFAULT_SCENARIO_CONFIG)
    summary = train_model(cfg, checkpoint_path=Path("data/04_predictions/fire_unet.pt"))
    print(f"Trained {summary['architecture']} -> {summary['checkpoint_path']}")
    print(f"Final train BCE: {summary['final_train_bce_loss']} | Val Brier: {summary['val_brier_score']}")


if __name__ == "__main__":
    main()
