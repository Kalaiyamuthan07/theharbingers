"""Learn the fire-spread kernel from organiser data and tune the Blackout filter on CAL01.

Step 1 fits a logistic transition law on ``historical_transitions.csv`` (training scenarios
0..83 only): did a cell next to a burning cell ignite within one 10-minute step?
Step 2 picks the filter settings on CAL01 checkpoints 18, 30 and 42 only. Checkpoints 54 and 66
are never read here, and neither BLIND scenario is ever used.
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from fireline.blackout.estimator import run_ensemble_estimator
from fireline.blackout.evaluate import score_forecast
from fireline.blackout.forecast import generate_forecast
from fireline.blackout.packets import (
    DEFAULT_RAW_DIR,
    load_calibration_truth,
    load_packet_stream,
    load_terrain,
)
from fireline.blackout.reliability import fit_source_reliability
from fireline.simulation.engine import FireSim, load_sim_config

FIT_CHECKPOINTS = (18, 30, 42)
TRAIN_SCENARIOS_BELOW = 84
FEATURES = ("fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m")
TARGETS = ("active_now", "affected_now", "new_30", "new_60")
CONFIG_PATH = Path("configs/cal01_fit.yaml")


def fit_transition_kernel(raw_dir: Path = DEFAULT_RAW_DIR) -> dict[str, float]:
    """Fit the logistic transition law with LBFGS on training scenarios only."""
    df = pd.read_csv(raw_dir / "core_reference" / "historical_transitions.csv").drop_duplicates()
    cols = list(FEATURES)
    df = df[df["scenario_id"] < TRAIN_SCENARIOS_BELOW].dropna()
    df = df[(df[cols] > -900).all(axis=1)]
    x = torch.tensor(df[cols].to_numpy(), dtype=torch.float64)
    y = torch.tensor(df["ignited_next_step"].to_numpy(), dtype=torch.float64)
    mu, sd = x.mean(0), x.std(0)
    z = (x - mu) / sd
    coef = torch.zeros(len(cols) + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([coef], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logit = coef[0] + z @ coef[1:]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
        loss.backward()
        return loss

    opt.step(closure)
    slopes = coef.detach()[1:] / sd
    kernel = {name: round(float(v), 6) for name, v in zip(cols, slopes)}
    kernel["intercept"] = round(float(coef.detach()[0] - (slopes * mu).sum()), 6)
    return kernel


_CTX: dict[str, Any] = {}


def _init_worker(raw_dir: str) -> None:
    torch.set_num_threads(1)
    truth = load_calibration_truth(raw_dir, "CAL01")
    stream = load_packet_stream("CAL01", raw_dir)
    _CTX.update(
        truth=truth,
        stream=stream,
        terrain=load_terrain(raw_dir),
        rel=fit_source_reliability(stream, truth, fit_cutoffs=FIT_CHECKPOINTS),
    )


def _score(job: tuple[int, dict[str, Any], dict[str, Any], int, int, int]) -> tuple[int, dict]:
    idx, cfg, est_opts, checkpoint, seed, n_members = job
    sim = FireSim(cfg, device="cpu")
    est = run_ensemble_estimator(
        sim=sim,
        stream=_CTX["stream"],
        terrain=_CTX["terrain"],
        checkpoint=checkpoint,
        n_members=n_members,
        source_stats=_CTX["rel"],
        seed=seed,
        **est_opts,
    )
    fc = generate_forecast(sim, est, seed=seed + 1000)
    return idx, score_forecast(fc, _CTX["truth"][checkpoint])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--members", type=int, default=96)
    parser.add_argument("--dry-run", action="store_true", help="Print results, keep the config.")
    args = parser.parse_args()

    kernel = fit_transition_kernel(Path(args.raw_dir))
    base = load_sim_config(CONFIG_PATH)
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for scale, recovery, temper, neg in itertools.product(
        (0.5, 0.6, 0.7, 0.8, 0.9), (True, False), (0.08, 0.2), (0.25, 1.0)
    ):
        cfg = yaml.safe_load(yaml.safe_dump(base))
        cfg["physics"]["transition_kernel"] = {**kernel, "hazard_scale": scale}
        candidates.append((cfg, {"recovery": recovery, "temper": temper, "neg_weight": neg}))

    jobs = [
        (i, cfg, opts, ck, seed, args.members)
        for i, (cfg, opts) in enumerate(candidates)
        for ck in reversed(FIT_CHECKPOINTS)
        for seed in (42, 1)
    ]
    # "spawn" is required: forking after autograd has started its threads deadlocks.
    with get_context("spawn").Pool(
        args.workers, initializer=_init_worker, initargs=(args.raw_dir,)
    ) as pool:
        scored = pool.map(_score, jobs, chunksize=2)

    table = []
    for i, (cfg, opts) in enumerate(candidates):
        mine = [s for j, s in scored if j == i]
        briers = {t: float(np.mean([m[t]["brier"] for m in mine])) for t in TARGETS}
        table.append(
            {
                "hazard_scale": cfg["physics"]["transition_kernel"]["hazard_scale"],
                **opts,
                "objective_sum_brier": round(sum(briers.values()), 5),
                **{f"{t}_brier": round(v, 5) for t, v in briers.items()},
                "affected_iou": round(float(np.mean([m["affected_now"]["iou"] for m in mine])), 4),
                "new_60_pr_auc": round(float(np.mean([m["new_60"]["pr_auc"] for m in mine])), 4),
            }
        )
    order = sorted(range(len(table)), key=lambda i: table[i]["objective_sum_brier"])
    print(json.dumps({"kernel": kernel, "top": [table[i] for i in order[:8]]}, indent=1))
    if args.dry_run:
        return

    best_cfg, best_opts = candidates[order[0]]
    best_cfg["estimator"] = {
        "n_members": 256,
        **best_opts,
        "local_radius": 5.0,
        "local_temper": 0.6,
        "local_window": 3,
        "field_report": {"false_alarm_rate": 0.05, "miss_rate": 0.05},
    }
    best_cfg["calibration"] = {
        "scenario_id": "CAL01",
        "kernel_source": "core_reference/historical_transitions.csv, scenarios 0..83",
        "fit_checkpoints": list(FIT_CHECKPOINTS),
        "dev_checkpoints": [54, 66],
        "objective": "sum of Brier over active/affected/new_30/new_60 on fit cutoffs only",
        "n_candidates": len(candidates),
        "metrics_on_fit": table[order[0]],
    }
    CONFIG_PATH.write_text(yaml.safe_dump(best_cfg, sort_keys=False), encoding="utf-8")
    print(f"Saved {CONFIG_PATH}")


if __name__ == "__main__":
    main()
