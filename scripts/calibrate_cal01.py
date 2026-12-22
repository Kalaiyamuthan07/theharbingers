"""Fit FireSim parameters on earlier CAL01 checkpoints (18, 30, 42) and save to configs/.

Checkpoints 54 and 66 are strictly HELD OUT for Phase 3 validation.
Uses only ``visible_packets(checkpoint)`` for weather observations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from fireline.blackout.packets import (
    DEFAULT_RAW_DIR,
    cell_id_to_rc,
    load_calibration_truth,
    load_packet_stream,
    load_terrain,
    visible_packets,
)
from fireline.simulation.engine import (
    BURNED,
    BURNING,
    NONFUEL,
    UNBURNED,
    FireSim,
    SimBatchState,
    load_sim_config,
)

FIT_CHECKPOINTS = (18, 30, 42)
HOLDOUT_CHECKPOINTS = (54, 66)


def _mean_visible_wind(stream: Any, max_step: int) -> tuple[float, float, float]:
    """Return (wind_speed_mps, wind_from_deg, moisture_proxy) from visible weather packets."""
    _, wp = visible_packets(stream, max_step)
    valid_ws = [p.wind_speed_mps for p in wp if p.wind_speed_mps is not None]
    valid_wd = [p.wind_from_deg for p in wp if p.wind_from_deg is not None]
    valid_hu = [p.humidity_frac for p in wp if p.humidity_frac is not None]
    ws = float(np.median(valid_ws)) if valid_ws else 6.0
    if valid_wd:
        rad = np.deg2rad(valid_wd)
        wd = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
    else:
        wd = 90.0
    # Simple equilibrium moisture proxy from RH
    moist = float(np.clip(0.05 + 0.30 * np.median(valid_hu), 0.06, 0.30)) if valid_hu else 0.14
    return ws, wd, moist


def _evaluate_candidate(
    base_cfg: dict[str, Any],
    terr: dict[str, Any],
    truth: dict[int, dict[str, np.ndarray]],
    wind_by_step: dict[int, tuple[float, float]],
    base_r0: float,
    burn_dur: int,
    n_mc: int = 8,
    seed: int = 42,
) -> dict[str, float]:
    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    cfg["physics"]["base_r0_m_per_min"] = float(base_r0)
    cfg["physics"]["default_burn_duration_steps"] = int(burn_dur)
    sim = FireSim(cfg, device="cpu")
    gen = torch.Generator(device=sim.device).manual_seed(seed)

    ir, ic = cell_id_to_rc("C2015")
    elev = torch.from_numpy(terr["elevation_m"]).unsqueeze(0).expand(n_mc, -1, -1).clone()
    fuel = torch.from_numpy(terr["fuel_density"]).unsqueeze(0).expand(n_mc, -1, -1).clone()
    moist = torch.from_numpy(terr["fuel_moisture"]).unsqueeze(0).expand(n_mc, -1, -1).clone()
    burnable = torch.from_numpy(terr["burnable"]).unsqueeze(0).expand(n_mc, -1, -1)

    state = torch.full((n_mc, 64, 64), UNBURNED, dtype=torch.long)
    state[~burnable] = NONFUEL
    state[:, ir, ic] = BURNING

    default_ws, default_wd = wind_by_step[FIT_CHECKPOINTS[0]]
    batch = SimBatchState(
        state=state,
        burn_age=torch.zeros_like(state),
        elevation=elev,
        fuel_density=fuel,
        fuel_moisture=moist,
        wind_speed=torch.full((n_mc, 64, 64), default_ws, dtype=torch.float32),
        wind_dir_from=torch.full((n_mc, 64, 64), default_wd, dtype=torch.float32),
        suppression_timer=torch.zeros_like(state),
    )

    ious_aff: list[float] = []
    area_errs: list[float] = []
    briers: list[float] = []
    for step in range(1, max(FIT_CHECKPOINTS) + 1):
        # Update wind using only packets visible up to min(step, max fit cutoff)
        ws, wd = wind_by_step.get(step, (default_ws, default_wd))
        batch.wind_speed.fill_(ws)
        batch.wind_dir_from.fill_(wd)
        batch, _ = sim.step(batch, gen)
        if step in FIT_CHECKPOINTS:
            aff_p = ((batch.state == BURNING) | (batch.state == BURNED)).float().mean(dim=0).numpy()
            aff_t = truth[step]["affected_now"]
            pred = (aff_p >= 0.5).astype(np.float32)
            inter = float((pred * aff_t).sum())
            union = float(((pred + aff_t) > 0).sum())
            ious_aff.append(inter / max(union, 1.0))
            area_errs.append(abs(float(aff_p.sum()) - float(aff_t.sum())) / max(float(aff_t.sum()), 1.0))
            briers.append(float(np.mean((aff_p - aff_t) ** 2)))

    return {
        "mean_iou": round(float(np.mean(ious_aff)), 4),
        "mean_rel_area_err": round(float(np.mean(area_errs)), 4),
        "mean_brier": round(float(np.mean(briers)), 5),
    }


def main() -> None:
    raw_dir = DEFAULT_RAW_DIR
    base_cfg = load_sim_config("configs/sim.yaml")
    terr = load_terrain(raw_dir)
    truth = load_calibration_truth(raw_dir, "CAL01")
    stream = load_packet_stream("CAL01", raw_dir)

    # Precompute causal wind schedule strictly from visible_packets(min(step, 42))
    wind_by_step: dict[int, tuple[float, float]] = {}
    last_ws, last_wd, _ = _mean_visible_wind(stream, 18)
    for step in range(1, max(FIT_CHECKPOINTS) + 1):
        _, wp = visible_packets(stream, min(step, max(FIT_CHECKPOINTS)))
        recent = [p for p in wp if p.event_step <= step and p.has_valid_wind]
        if recent:
            last_ws = float(np.median([p.wind_speed_mps for p in recent[-24:]]))
            rad = np.deg2rad([p.wind_from_deg for p in recent[-24:]])
            last_wd = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
        wind_by_step[step] = (last_ws, last_wd)

    best: dict[str, Any] | None = None
    results: list[dict[str, Any]] = []
    for base_r0 in (4.0, 5.5, 7.0, 8.5, 10.0, 12.0, 14.0):
        for burn_dur in (12, 18, 24):
            metrics = _evaluate_candidate(
                base_cfg, terr, truth, wind_by_step, base_r0=base_r0, burn_dur=burn_dur, n_mc=6
            )
            entry = {"base_r0_m_per_min": base_r0, "burn_duration_steps": burn_dur, **metrics}
            results.append(entry)
            if best is None or metrics["mean_iou"] > best["mean_iou"]:
                best = entry

    assert best is not None
    out_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    out_cfg["physics"]["base_r0_m_per_min"] = float(best["base_r0_m_per_min"])
    out_cfg["physics"]["default_burn_duration_steps"] = int(best["burn_duration_steps"])
    out_cfg["calibration"] = {
        "scenario_id": "CAL01",
        "fit_checkpoints": list(FIT_CHECKPOINTS),
        "holdout_checkpoints": list(HOLDOUT_CHECKPOINTS),
        "metrics_on_fit": {
            "mean_iou": best["mean_iou"],
            "mean_rel_area_err": best["mean_rel_area_err"],
            "mean_brier": best["mean_brier"],
        },
        "note": "Fitted strictly on CAL01 steps 18, 30, 42; steps 54, 66 held out.",
    }
    Path("configs/cal01_fit.yaml").write_text(yaml.safe_dump(out_cfg, sort_keys=False), encoding="utf-8")
    print(json.dumps({"best": best, "n_candidates": len(results)}, indent=2))


if __name__ == "__main__":
    main()
