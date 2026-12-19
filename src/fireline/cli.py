"""Typer CLI entry point: `fireline simulate | train | evaluate`."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from fireline.agents.coordinator import GreedyCoordinator
from fireline.config import DEFAULT_SCENARIO_CONFIG, load_scenario
from fireline.data.synthetic import generate_scenario
from fireline.evaluation.metrics import compute_run_metrics, evaluate_comparison, save_scorecard
from fireline.predictive.train import train_model
from fireline.simulation.grid import run_simulation

app = typer.Typer(help="Fireline — offline wildfire simulation, prediction, and containment CLI.")
console = Console()


@app.command()
def simulate(
    scenario: Path = typer.Option(DEFAULT_SCENARIO_CONFIG, help="Path to scenario YAML."),
    strategy: str = typer.Option("greedy_optimised", help="baseline | greedy_optimised"),
    steps: int | None = typer.Option(None, help="Override simulation steps."),
    seed: int | None = typer.Option(None, help="Override RNG seed."),
) -> None:
    """Run a single wildfire simulation and print summary metrics."""
    cfg = load_scenario(scenario)
    landscape = generate_scenario(cfg, seed=seed)
    coord = GreedyCoordinator() if strategy != "baseline" else None
    result = run_simulation(landscape, cfg, strategy=strategy, coordinator=coord, steps=steps, seed=seed)
    metrics = compute_run_metrics(result)

    table = Table(title=f"Fireline Simulation — {metrics['scenario_name']} ({strategy})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    for key in (
        "steps_run",
        "contained",
        "containment_time_min",
        "total_burned_area_ha",
        "contained_area_ha",
        "peak_burning_cells",
        "total_unit_distance_km",
        "total_water_consumed",
        "weather_events_handled",
    ):
        table.add_row(key, str(metrics[key]))
    console.print(table)


@app.command()
def train(
    scenario: Path = typer.Option(DEFAULT_SCENARIO_CONFIG, help="Path to scenario YAML."),
    epochs: int = typer.Option(6, help="Training epochs."),
    episodes: int = typer.Option(6, help="Synthetic training episodes."),
    steps_per_ep: int = typer.Option(16, help="Steps per synthetic episode."),
    out: Path = typer.Option(Path("data/04_predictions/fire_unet.pt"), help="Checkpoint path."),
) -> None:
    """Train the PyTorch FireUNet spread predictor on offline synthetic trajectories."""
    cfg = load_scenario(scenario)
    summary = train_model(cfg, checkpoint_path=out, epochs=epochs, n_episodes=episodes, steps_per_ep=steps_per_ep)
    console.print("[bold green]Training complete[/bold green]")
    console.print(json.dumps(summary, indent=2))


@app.command()
def evaluate(
    scenario: Path = typer.Option(DEFAULT_SCENARIO_CONFIG, help="Path to scenario YAML."),
    steps: int | None = typer.Option(None, help="Override simulation steps."),
    seed: int | None = typer.Option(None, help="Override RNG seed."),
    out: Path = typer.Option(Path("data/04_predictions/scorecard_baseline_vs_opt.json"), help="Scorecard JSON path."),
) -> None:
    """Compare baseline (no intervention) vs. greedy_optimised under identical initial conditions."""
    cfg = load_scenario(scenario)
    landscape = generate_scenario(cfg, seed=seed)

    base_res = run_simulation(landscape, cfg, strategy="baseline", steps=steps, seed=seed)
    opt_res = run_simulation(
        landscape,
        cfg,
        strategy="greedy_optimised",
        coordinator=GreedyCoordinator(),
        steps=steps,
        seed=seed,
    )

    pred_metrics_path = Path("data/04_predictions/fire_unet.metrics.json")
    pred_metrics = json.loads(pred_metrics_path.read_text(encoding="utf-8")) if pred_metrics_path.exists() else None
    scorecard = evaluate_comparison(base_res, opt_res, predictive_metrics=pred_metrics)
    saved = save_scorecard(scorecard, out)

    table = Table(title=f"Baseline vs. Optimised Scorecard — {scorecard['scenario_name']}")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline", justify="right")
    table.add_column("Optimised", justify="right", style="green")
    b, o = scorecard["baseline"], scorecard["optimised"]
    table.add_row("Total burned area (ha)", f"{b['total_burned_area_ha']}", f"{o['total_burned_area_ha']}")
    table.add_row("Contained", str(b["contained"]), str(o["contained"]))
    table.add_row("Containment time (min)", str(b["containment_time_min"]), str(o["containment_time_min"]))
    table.add_row("Peak burning cells", str(b["peak_burning_cells"]), str(o["peak_burning_cells"]))
    table.add_row("Water consumed", str(b["total_water_consumed"]), str(o["total_water_consumed"]))
    table.add_row("Unit travel (km)", str(b["total_unit_distance_km"]), str(o["total_unit_distance_km"]))
    console.print(table)
    console.print(
        f"[bold]Reduction:[/bold] {scorecard['deltas']['burned_area_reduction_pct']}% "
        f"({scorecard['deltas']['burned_area_saved_ha']} ha saved) | saved -> {saved}"
    )


if __name__ == "__main__":
    app()
