"""Compare dispatch strategies when crews see only the Blackout estimate, not the true fire."""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from prometheus.data.organiser import load_organiser_terrain, load_organiser_weather
from prometheus.evaluation.hidden_fire import HiddenFireObserver
from prometheus.evaluation.organiser_episode import run_organiser_episode
from prometheus.evaluation.stats import bootstrap_ci
from prometheus.services.blackout import DEFAULT_CONFIG, _stream, _terrain, sensor_model
from prometheus.simulation.engine import FireSim, load_sim_config

RAW = Path("data/01_raw")
WIND = {"steady_wind": None, "wind_shift_120deg": (12, 120.0)}


def _job(job: tuple[str, str, int, bool, int, int]) -> dict[str, object]:
    condition, strategy, seed, hidden, members, max_steps = job
    torch.set_num_threads(1)
    cfg = load_sim_config(DEFAULT_CONFIG)
    terr, wx = load_organiser_terrain(), load_organiser_weather(step=18)
    observers: list[HiddenFireObserver] = []

    def observe(ignition: tuple[int, int]) -> HiddenFireObserver:
        observers.append(
            HiddenFireObserver(
                sim=FireSim(cfg, device="cpu"),
                template=_stream("CAL01", RAW),
                sensors=sensor_model(RAW),
                terrain=_terrain(RAW),
                ignition=ignition,
                seed=seed,
                max_steps=max_steps,
                n_members=members,
                strategy_id=strategy,
                filter_options=cfg["local_filter"],
            )
        )
        return observers[0]

    res = run_organiser_episode(
        sim=FireSim(cfg, device="cpu"),
        terr_elev=terr.elevation_m,
        terr_fuel=terr.fuel_density,
        terr_moist=terr.fuel_moisture,
        wind_mps=wx.wind_speed_mps,
        wind_from_deg=wx.wind_from_deg,
        strategy_id=strategy,
        seed=seed,
        max_steps=max_steps,
        wind_shift=WIND[condition],
        observer_factory=observe if hidden else None,
    )
    brier = float(np.mean(observers[0].errors)) if observers else 0.0
    return {
        "condition": condition,
        "strategy": strategy,
        "view": "estimate" if hidden else "true_fire",
        "seed": seed,
        "active_brier": brier,
        **res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-seeds", type=int, default=50)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--members", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--strategies", default="B2,O1,O4")
    parser.add_argument("--out", default="reports/benchmark_hidden_fire.json")
    args = parser.parse_args()

    seeds = range(args.base_seed, args.base_seed + args.n_seeds)
    strategies = args.strategies.split(",")
    jobs = [
        (cond, sid, seed, hidden, args.members, args.max_steps)
        for hidden in (True, False)
        for cond in WIND
        for sid in strategies
        for seed in seeds
    ]
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=2)

    results: dict[str, dict[str, dict[str, object]]] = {}
    for cond in WIND:
        for view in ("estimate", "true_fire"):
            table: dict[str, object] = {}
            burned: dict[str, np.ndarray] = {}
            for sid in strategies:
                mine = [
                    r
                    for r in rows
                    if (r["condition"], r["view"], r["strategy"]) == (cond, view, sid)
                ]

                def col(key: str, mine: list[dict[str, object]] = mine) -> list[float]:
                    return [float(r[key]) for r in mine]  # type: ignore[arg-type]

                burned[sid] = np.array(col("burned_area_ha"))
                entry: dict[str, object] = {
                    "burned_area_ha": bootstrap_ci(burned[sid], seed=args.base_seed),
                    "contained_rate": round(float(np.mean(col("contained"))), 3),
                    "containment_min": bootstrap_ci(col("containment_min"), seed=args.base_seed),
                    "drops_used": round(float(np.mean(col("drops_used"))), 1),
                    "false_callouts": round(float(np.mean(col("false_callouts"))), 1),
                    "travel_km": round(float(np.mean(col("travel_km"))), 1),
                }
                if view == "estimate":
                    entry["active_brier"] = round(float(np.mean(col("active_brier"))), 4)
                if sid != "B2" and "B2" in burned:
                    diff = burned[sid] - burned["B2"]
                    entry["diff_vs_B2_ha"] = bootstrap_ci(diff, seed=args.base_seed)
                    entry["wilcoxon_p_vs_B2"] = float(f"{wilcoxon(diff).pvalue:.3g}")
                    entry["seeds_worse_than_B2"] = int((diff > 0).sum())
                table[sid] = entry
            results.setdefault(cond, {})[view] = table

    payload = {
        "is_synthetic": True,
        "n_seeds": args.n_seeds,
        "base_seed": args.base_seed,
        "n_members": args.members,
        "max_steps": args.max_steps,
        "strategy_tuning_seeds": "O4 target threshold chosen on seeds 5000..5013",
        "conditions": results,
        "note": (
            "Generated fires on organiser terrain and crews. Packets follow the real CAL01 "
            "schedule and delays with readings drawn from the fitted sensor model, plus DRONE_B "
            "and GROUND_A faults. Crews report what they see within two cells. The filter and the "
            "true fire share the same spread kernel, so expect smaller gains on real fires."
        ),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
