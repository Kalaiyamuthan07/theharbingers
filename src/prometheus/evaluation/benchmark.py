"""Paired multi-seed benchmark (N=100 seeds) with 95% bootstrap CIs and Wilcoxon test."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from prometheus.evaluation.robustness import run_episode
from prometheus.evaluation.stats import bootstrap_ci


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float | None:
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        res = wilcoxon(a, b)
        return round(float(res.pvalue), 6)
    except Exception:
        return None


def run_paired_benchmark(
    strategies: tuple[str, ...] = ("B0", "B2", "O1"),
    n_seeds: int = 100,
    base_seed: int = 1000,
    max_steps: int = 36,
    out_dir: str | Path = "reports",
) -> dict[str, Any]:
    """Run N paired seeds per strategy and save JSON + CSV reports."""
    rows: list[dict[str, Any]] = []
    by_strat: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}

    for i in range(n_seeds):
        seed = base_seed + i
        for sid in strategies:
            ep = run_episode(sid, "nominal", seed=seed, max_steps=max_steps)
            by_strat[sid].append(ep)
            rows.append(ep)

    summary: dict[str, dict[str, Any]] = {}
    burned_arrays: dict[str, np.ndarray] = {}

    for sid in strategies:
        eps = by_strat[sid]
        b = np.array([e["burned_area_ha"] for e in eps], dtype=np.float64)
        a = np.array([e.get("assets_lost", 0.0) for e in eps], dtype=np.float64)
        c = np.array([e["containment_step"] for e in eps], dtype=np.float64)
        d = np.array([e["drops_used"] for e in eps], dtype=np.float64)
        t = np.array([e["travel_distance_m"] for e in eps], dtype=np.float64)
        burned_arrays[sid] = b
        summary[sid] = {
            "burned_area_ha": bootstrap_ci(b, seed=base_seed),
            "assets_lost": bootstrap_ci(a, seed=base_seed),
            "containment_steps": bootstrap_ci(c, seed=base_seed),
            "containment_time_min": bootstrap_ci(c * 10.0, seed=base_seed),
            "drops_used": bootstrap_ci(d, seed=base_seed),
            "travel_distance_m": bootstrap_ci(t, seed=base_seed),
            "travel_distance_km": bootstrap_ci(t / 1000.0, seed=base_seed),
            "contained_rate": round(float(np.mean([e["contained"] for e in eps])), 3),
            "never_contained_rate": round(float(1.0 - np.mean([e["contained"] for e in eps])), 3),
        }

    b0_mean = max(summary["B0"]["burned_area_ha"]["mean"], 1e-6) if "B0" in summary else 1.0
    b2_mean = max(summary["B2"]["burned_area_ha"]["mean"], 1e-6) if "B2" in summary else 1.0

    for sid in strategies:
        mean_ha = summary[sid]["burned_area_ha"]["mean"]
        summary[sid]["reduction_vs_B0_pct"] = round(100.0 * (b0_mean - mean_ha) / b0_mean, 2)
        summary[sid]["reduction_vs_B2_pct"] = round(100.0 * (b2_mean - mean_ha) / b2_mean, 2)
        if "B0" in burned_arrays and sid != "B0":
            summary[sid]["wilcoxon_p_vs_B0"] = _paired_wilcoxon(
                burned_arrays["B0"], burned_arrays[sid]
            )
        if "B2" in burned_arrays and sid != "B2":
            diff_vs_b2 = burned_arrays[sid] - burned_arrays["B2"]
            summary[sid]["diff_vs_B2_ha"] = bootstrap_ci(diff_vs_b2, seed=base_seed)
            summary[sid]["wilcoxon_p_vs_B2"] = _paired_wilcoxon(
                burned_arrays["B2"], burned_arrays[sid]
            )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_seeds": n_seeds,
        "base_seed": base_seed,
        "max_steps": max_steps,
        "strategies": list(strategies),
        "summary": summary,
    }
    (out_p / "benchmark_100seeds.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with open(out_p / "benchmark_100seeds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return payload
