"""Unit tests for evaluation metrics and scorecard generation."""

from fireline.agents.coordinator import GreedyCoordinator
from fireline.config import DEFAULT_SCENARIO_CONFIG, load_scenario
from fireline.data.synthetic import generate_scenario
from fireline.evaluation.metrics import compute_run_metrics, evaluate_comparison
from fireline.simulation.grid import run_simulation


def test_scorecard_contains_all_evaluation_sections():
    cfg = load_scenario(DEFAULT_SCENARIO_CONFIG)
    landscape = generate_scenario(cfg, seed=42)
    base = run_simulation(landscape, cfg, strategy="baseline", steps=20, seed=42)
    opt = run_simulation(
        landscape,
        cfg,
        strategy="greedy_optimised",
        coordinator=GreedyCoordinator(),
        steps=20,
        seed=42,
    )

    bm = compute_run_metrics(base)
    om = compute_run_metrics(opt)
    assert bm["total_burned_area_ha"] >= 0.0
    assert om["total_burned_area_ha"] >= 0.0

    sc = evaluate_comparison(base, opt)
    expected_keys = {
        "data_quality_and_preprocessing",
        "predictive_model_performance",
        "simulation_consistency",
        "resource_allocation_efficiency",
        "burned_area_and_containment_time",
        "resource_consumption_and_travel",
        "environmental_adaptability",
        "implementation_and_reproducibility",
    }
    assert expected_keys.issubset(sc["evaluation_parameters"].keys())
