"""FastAPI application serving Mission Day + Standout Features (strictly offline)."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from prometheus.agents.units import load_fleet
from prometheus.api.schemas import HealthResponse, MissionRunRequest
from prometheus.evaluation.stats import bootstrap_ci, config_hash
from prometheus.mission.adapter import profile_mission_file
from prometheus.mission.runner import run_mission_pipeline
from prometheus.models.predict import predict_ignition, predict_spread
from prometheus.optimisation.firebreak import plan_dozer_firebreaks
from prometheus.optimisation.strategies import StrategyContext, make_strategy
from prometheus.scenarios.adapter import (
    UnsafeUploadError,
    profile_scenario_file,
    sanitize_scenario_id,
    validate_upload_safety,
)
from prometheus.scenarios.importer import import_scenario_pipeline
from prometheus.scenarios.library import list_scenarios
from prometheus.services import blackout as _blackout_service  # noqa: F401
from prometheus.services import dispatch as _dispatch_service
from prometheus.simulation.engine import BURNED, BURNING, FireSim, load_sim_config

# The service modules above are imported at startup on purpose: the page asks for a forecast and a
# plan at the same moment, and first-time imports from two request threads can deadlock.
IMPORTS_DIR = Path("data/imports")
MISSION_DIR = Path("data/mission")
SCENARIOS_DIR = Path("configs/scenarios")
MISSION_YAML = Path("configs/missions/last_run.yaml")
REPORTS_DIR = Path("reports")
WEB_DIST_DIR = Path("web/dist")
REPORT_STATES = frozenset({"burning", "unburned", "burned", "suppressed"})
_DRAFT_SCENARIOS: dict[str, str] = {}

_DEFAULT_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]
_env_origins = os.getenv("PROMETHEUS_ALLOWED_ORIGINS", "").strip()
ALLOWED_ORIGINS = (
    [o.strip() for o in _env_origins.split(",") if o.strip()] if _env_origins else _DEFAULT_ORIGINS
)


def _prepare_plans() -> None:
    """Work out every scenario's plan in advance so the map never waits for one."""
    for sid in ("BLIND02", "BLIND01", "CAL01"):
        for step in (18, 30, 42, 54, 66):
            try:
                _dispatch_service.plan_organiser_dispatch(sid, step)
            except (FileNotFoundError, ValueError):
                return  # organiser data is absent; the interface explains how to add it


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    if os.getenv("PROMETHEUS_PREPARE", "1") == "1":
        threading.Thread(target=_prepare_plans, daemon=True).start()
    yield


app = FastAPI(title="Prometheus API", version="1.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# Upper limits keep one request from tying up the server.
CheckpointParam = Annotated[int, PathParam(ge=0, le=72)]
StepsParam = Annotated[int, Query(ge=1, le=72)]


class WhatIfRequest(BaseModel):
    wind_speed_mps: float = Field(6.0, ge=0, le=60)
    wind_dir_from_deg: float = Field(225.0, ge=0, le=360)
    fuel_moisture: float = Field(0.12, ge=0, le=1)
    ignition_row: int = Field(38, ge=0, le=63)
    ignition_col: int = Field(24, ge=0, le=63)
    wind_shift_step: int = Field(12, ge=0, le=72)
    n_ensemble: int = Field(6, ge=1, le=64)
    max_steps: int = Field(24, ge=1, le=72)
    seed: int = 42


class IgnitionPredictRequest(BaseModel):
    temp_c: float = Field(34.0, ge=-40, le=65)
    humidity: float = Field(0.28, ge=0, le=1)
    wind_speed: float = Field(8.5, ge=0, le=60)
    fuel_moisture: float = Field(0.11, ge=0, le=1)
    ndvi: float = Field(0.68, ge=-1, le=1)
    slope: float = Field(18.0, ge=0, le=90)
    dist_road: float = Field(0.8, ge=0, le=1000)
    pop: float = Field(0.45, ge=0, le=1)


class SpreadPredictRequest(BaseModel):
    wind_speed_mps: float = Field(7.0, ge=0, le=60)
    wind_dir_from_deg: float = Field(225.0, ge=0, le=360)
    fuel_moisture: float = Field(0.11, ge=0, le=1)
    ignition_row: int = Field(38, ge=0, le=63)
    ignition_col: int = Field(24, ge=0, le=63)
    mc_samples: int = Field(6, ge=1, le=32)
    seed: int = 42


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/scenarios")
def get_scenarios() -> dict[str, Any]:
    """List built-in demo scenarios and imported scenarios."""
    return {"scenarios": list_scenarios(SCENARIOS_DIR)}


@app.post("/scenarios/import")
async def scenario_import(file: UploadFile = File(...)) -> dict[str, Any]:
    """Safely save an uploaded scenario file into sandboxed `data/imports/` and profile it."""
    IMPORTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "upload.csv").name
    contents = await file.read()
    try:
        validate_upload_safety(safe_name, len(contents))
    except UnsafeUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sid = sanitize_scenario_id(safe_name)
    dest = IMPORTS_DIR / safe_name
    dest.write_bytes(contents)
    try:
        prof = profile_scenario_file(dest, scenario_id=sid)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _DRAFT_SCENARIOS[sid] = str(dest)
    return prof.to_dict()


@app.post("/scenarios/{scenario_id}/confirm")
def scenario_confirm(scenario_id: str) -> dict[str, Any]:
    """Confirm mapping for a draft scenario before full analysis."""
    sid = sanitize_scenario_id(scenario_id)
    src = _DRAFT_SCENARIOS.get(sid)
    if not src or not Path(src).exists():
        raise HTTPException(status_code=404, detail=f"Draft scenario '{sid}' not found.")
    return {"scenario_id": sid, "status": "confirmed", "source_file": src}


@app.post("/scenarios/{scenario_id}/analyse")
def scenario_analyse(
    scenario_id: str,
    n_ensemble: Annotated[int, Query(ge=1, le=32)] = 6,
    n_seeds: Annotated[int, Query(ge=1, le=20)] = 4,
) -> dict[str, Any]:
    """Run cleaning, drift check, ensemble prediction, B0/B2/O3 comparison, and export report."""
    sid = sanitize_scenario_id(scenario_id)
    src = _DRAFT_SCENARIOS.get(sid)
    if not src or not Path(src).exists():
        raise HTTPException(status_code=404, detail=f"Draft scenario '{sid}' not found.")
    return import_scenario_pipeline(
        source_file=src,
        scenario_id=sid,
        n_ensemble=n_ensemble,
        n_seeds=n_seeds,
        max_steps=36,
        out_dir=REPORTS_DIR,
        scenarios_dir=SCENARIOS_DIR,
    )


@app.post("/mission/upload")
async def mission_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    MISSION_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "upload.csv").name
    contents = await file.read()
    try:
        validate_upload_safety(safe_name, len(contents))
    except UnsafeUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    dest = MISSION_DIR / safe_name
    dest.write_bytes(contents)
    try:
        prof = profile_mission_file(dest)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return prof.to_dict()


def _resolve_allowed_mission_source(raw_path: str) -> Path:
    src = Path(raw_path).resolve()
    allowed_roots = [MISSION_DIR.resolve(), Path("data").resolve()]
    if not any(src.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=400,
            detail="source_file must reside inside data/mission/ or data/.",
        )
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"Source file not found: {raw_path}")
    return src


@app.post("/mission/run")
def mission_run(req: MissionRunRequest) -> dict[str, Any]:
    src = _resolve_allowed_mission_source(req.source_file)
    return run_mission_pipeline(
        source_file=src,
        mission_id=req.mission_id,
        n_ensemble=req.n_ensemble,
        n_seeds=req.n_seeds,
        max_steps=req.max_steps,
        out_dir=REPORTS_DIR,
        mission_yaml_path=MISSION_YAML,
    )


@app.post("/whatif")
def whatif_simulate(req: WhatIfRequest) -> dict[str, Any]:
    """Sub-second live ensemble fan + wind-shift replan marker + firebreak + explanation."""
    sim_cfg = load_sim_config("configs/sim.yaml")
    sim = FireSim(sim_cfg, device="cpu")
    base = sim.random_batch(1, seed=req.seed)
    base.wind_speed.fill_(req.wind_speed_mps)
    base.wind_dir_from.fill_(req.wind_dir_from_deg)
    base.fuel_moisture.fill_(req.fuel_moisture)
    base.state.zero_()
    ir = int(np.clip(req.ignition_row, 1, sim.h - 2))
    ic = int(np.clip(req.ignition_col, 1, sim.w - 2))
    base.state[0, ir : ir + 2, ic : ic + 2] = BURNING

    prob_acc = np.zeros((sim.h, sim.w), dtype=np.float32)
    ens_burned: list[float] = []
    for k in range(max(1, req.n_ensemble)):
        gen = torch.Generator(device=sim.device).manual_seed(req.seed + 100 + k)
        cur = base
        for t in range(req.max_steps):
            if t == req.wind_shift_step:
                cur = type(cur)(
                    state=cur.state,
                    burn_age=cur.burn_age,
                    elevation=cur.elevation,
                    fuel_density=cur.fuel_density,
                    fuel_moisture=cur.fuel_moisture,
                    wind_speed=cur.wind_speed,
                    wind_dir_from=(cur.wind_dir_from + 90.0) % 360.0,
                    suppression_timer=cur.suppression_timer,
                )
            cur, _ = sim.step(cur, gen)
        mask = ((cur.state[0] == BURNING) | (cur.state[0] == BURNED)).float().cpu().numpy()
        prob_acc += mask / max(1, req.n_ensemble)
        ens_burned.append(float(mask.sum()))

    # Explainable dispatch + dozer firebreak preview at step 0
    fleet = load_fleet("configs/agents.yaml")
    asset_val = np.full((sim.h, sim.w), 0.5, dtype=np.float32)
    asset_val[24:40, 24:40] = 1.0
    ctx = StrategyContext(
        step=0,
        sim=sim,
        batch=base,
        units=fleet,
        asset_value=asset_val,
        last_wind_dir_deg=req.wind_dir_from_deg,
        seed=req.seed,
    )
    o3_actions = make_strategy("O3").act(ctx)
    firebreaks = plan_dozer_firebreaks(fleet, base.state[0].cpu().numpy(), req.wind_dir_from_deg)
    ci = bootstrap_ci(ens_burned, seed=req.seed)

    return {
        "seed": req.seed,
        "config_hash": config_hash(req.model_dump()),
        "replan_marker_step": req.wind_shift_step,
        "burned_area_ci": ci,
        "max_burn_prob": round(float(prob_acc.max()), 4),
        "prob_grid_downsampled": prob_acc[::2, ::2].round(3).tolist(),
        "unit_explanations": [
            {
                "unit_id": a.unit_id,
                "action_type": a.action_type,
                "target": [a.target_row, a.target_col],
                "threat": a.threat,
                "travel_cost": a.travel_cost,
                "reason": a.reason,
            }
            for a in o3_actions
        ],
        "firebreak_cells": [[a.target_row, a.target_col] for a in firebreaks],
    }


@app.get("/pareto")
def pareto_curve() -> dict[str, Any]:
    """Return real paired-seed burned area vs. unit count Pareto curve from saved run."""
    pareto_p = REPORTS_DIR / "pareto_results.json"
    if pareto_p.exists():
        return json.loads(pareto_p.read_text(encoding="utf-8"))
    return {
        "curve": [],
        "is_synthetic": True,
        "note": "No saved Pareto run found (reports/pareto_results.json).",
    }


@app.get("/explain/ignition")
def explain_ignition() -> dict[str, Any]:
    """Return input-weight L2 feature importance for the trained IgnitionMLP."""
    ckpt = REPORTS_DIR / "ignition_mlp.pt"
    names = [
        "temp_c",
        "humidity",
        "wind_speed",
        "fuel_moisture",
        "ndvi",
        "slope",
        "dist_road",
        "pop",
    ]
    if not ckpt.exists():
        return {"available": False, "importances": []}
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    names = list(payload.get("feature_names", names))
    w = payload["state_dict"]["net.0.weight"].abs().mean(dim=0).numpy()
    w = w / max(float(w.sum()), 1e-8)
    ranked = sorted(
        [{"feature": n, "importance": round(float(v), 4)} for n, v in zip(names, w)],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return {"available": True, "method": "first_layer_weight_magnitude", "importances": ranked}


@app.get("/data/quality")
def data_quality() -> dict[str, Any]:
    """Return defects found in, and drift between, the organiser Blackout packet feeds."""
    saved = REPORTS_DIR / "data_quality.json"
    if not saved.exists():
        raise HTTPException(
            status_code=404, detail="Data report not found. Run: python prometheus.py data-report"
        )
    return {"available": True, **json.loads(saved.read_text(encoding="utf-8"))}


@app.get("/models")
def get_models() -> dict[str, Any]:
    """Return full model evaluation metrics (ignition & spread vs. baselines)."""
    full_p = REPORTS_DIR / "model_evaluation_full.json"
    if full_p.exists():
        return json.loads(full_p.read_text(encoding="utf-8"))
    return {"is_synthetic_holdout": True, "ignition": {}, "spread": {}}


@app.get("/compare")
def get_compare() -> dict[str, Any]:
    """Return paired benchmark summary with 95% bootstrap CIs and Wilcoxon p-values."""
    bench_p = REPORTS_DIR / "benchmark_organiser.json"
    if bench_p.exists():
        return json.loads(bench_p.read_text(encoding="utf-8"))
    rob_p = REPORTS_DIR / "robustness_results.json"
    if rob_p.exists():
        return json.loads(rob_p.read_text(encoding="utf-8"))
    return {"summary": {}, "note": "Run scripts/benchmark_organiser.py to populate."}


@app.post("/predict/ignition")
def api_predict_ignition(req: IgnitionPredictRequest) -> dict[str, Any]:
    """Run live calibrated PyTorch IgnitionMLP inference."""
    try:
        return predict_ignition(
            temp_c=req.temp_c,
            humidity=req.humidity,
            wind_speed=req.wind_speed,
            fuel_moisture=req.fuel_moisture,
            ndvi=req.ndvi,
            slope=req.slope,
            dist_road=req.dist_road,
            pop=req.pop,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/spread")
def api_predict_spread(req: SpreadPredictRequest) -> dict[str, Any]:
    """Run live PyTorch ResidualSpreadUNet inference (+1h/+3h/+6h) with MC-dropout."""
    try:
        return predict_spread(
            wind_speed_mps=req.wind_speed_mps,
            wind_dir_from_deg=req.wind_dir_from_deg,
            fuel_moisture=req.fuel_moisture,
            ignition_row=req.ignition_row,
            ignition_col=req.ignition_col,
            mc_samples=req.mc_samples,
            seed=req.seed,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/robustness")
def get_robustness() -> dict[str, Any]:
    """Return multi-perturbation robustness results across 6 disturbance scenarios."""
    rob_p = REPORTS_DIR / "robustness_results.json"
    if rob_p.exists():
        return json.loads(rob_p.read_text(encoding="utf-8"))
    return {"summary": {}, "note": "Robustness report not generated yet."}


@app.get("/evaluate/suite")
def get_evaluation_suite() -> dict[str, Any]:
    """Return unified dual-evaluation scorecard (Accuracy + Scenario Benchmarks)."""
    models_p = REPORTS_DIR / "model_evaluation_full.json"
    bench_p = REPORTS_DIR / "benchmark_organiser.json"
    rob_p = REPORTS_DIR / "robustness_results.json"
    return {
        "accuracy_eval": (
            json.loads(models_p.read_text(encoding="utf-8")) if models_p.exists() else {}
        ),
        "scenario_benchmark": (
            json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.exists() else {}
        ),
        "robustness": (json.loads(rob_p.read_text(encoding="utf-8")) if rob_p.exists() else {}),
        **{
            key: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            for key, p in (
                ("blackout_eval", REPORTS_DIR / "blackout_cal01_eval.json"),
                ("ignition_given", REPORTS_DIR / "ignition_given_metrics.json"),
                ("hidden_fire", REPORTS_DIR / "benchmark_hidden_fire.json"),
            )
        },
    }


def _simulate_organiser(strategy: str, seed: int, max_steps: int) -> dict[str, Any]:
    from prometheus.data.organiser import load_organiser_terrain, load_organiser_weather
    from prometheus.evaluation.organiser_episode import ever_burned, run_organiser_episode

    terr = load_organiser_terrain()
    wx = load_organiser_weather(step=18)
    frames: list[dict[str, Any]] = []
    try:
        res = run_organiser_episode(
            sim=FireSim(load_sim_config("configs/cal01_fit.yaml"), device="cpu"),
            terr_elev=terr.elevation_m,
            terr_fuel=terr.fuel_density,
            terr_moist=terr.fuel_moisture,
            wind_mps=wx.wind_speed_mps,
            wind_from_deg=wx.wind_from_deg,
            strategy_id=strategy,
            seed=seed,
            max_steps=max_steps,
            frames=frames,
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc
    states = [f["state"] for f in frames]
    return {
        "world": "organiser",
        "strategy": strategy,
        "seed": seed,
        "config_hash": config_hash({"strategy": strategy, "seed": seed, "max_steps": max_steps}),
        "wind": {"speed_mps": wx.wind_speed_mps, "from_deg": wx.wind_from_deg},
        "elevation": terr.elevation_m.round(1).tolist(),
        "frames": [st.astype(int).tolist() for st in states],
        "unit_frames": [f["units"] for f in frames],
        "burning_series": [int((st == BURNING).sum()) for st in states],
        "burned_series": [int(ever_burned(st).sum()) for st in states],
        "burned_area_ha": res["burned_area_ha"],
        "contained": bool(res["contained"]),
        "containment_min": res["containment_min"],
        "drops_used": int(res["drops_used"]),
        "travel_distance_m": round(res["travel_km"] * 1000.0, 1),
    }


@app.post("/simulate")
def simulate_frames(
    strategy: str = "O4",
    seed: int = 2000,
    max_steps: StepsParam = 30,
) -> dict[str, Any]:
    """Return elevation, step frames, unit tracks, and time series.

    Runs the benchmark episode on organiser terrain and crews; without organiser data it falls
    back to a generated landscape and says so in ``world``.
    """
    if (Path("data/01_raw/core_reference") / "terrain.csv").exists():
        return _simulate_organiser(strategy, seed, max_steps)
    sim_cfg = load_sim_config("configs/sim.yaml")
    sim = FireSim(sim_cfg, device="cpu")
    gen = torch.Generator(device=sim.device).manual_seed(seed)
    batch = sim.random_batch(1, seed=seed)
    elev = batch.elevation[0].cpu().numpy()
    init_state = batch.state[0].cpu().numpy()
    frames = [init_state[::2, ::2].astype(int).tolist()]
    burning_series = [int((init_state == BURNING).sum())]
    burned_series = [int(((init_state == BURNING) | (init_state == BURNED)).sum())]
    fleet = load_fleet("configs/agents.yaml")
    unit_frames = [
        [
            {
                "id": u.unit_id,
                "type": u.unit_type,
                "r": round(u.row / 2.0, 2),
                "c": round(u.col / 2.0, 2),
            }
            for u in fleet
        ]
    ]
    asset_val = np.full((sim.h, sim.w), 0.5, dtype=np.float32)
    asset_val[24:40, 24:40] = 1.0
    strat = make_strategy(strategy)
    last_wdir = float(batch.wind_dir_from[0, 0, 0].item())
    supp_dur = int(sim_cfg["physics"]["suppression_duration_steps"])

    from prometheus.evaluation.robustness import _move_and_apply

    for step in range(max_steps):
        for u in fleet:
            u.tick()
        ctx = StrategyContext(
            step=step,
            sim=sim,
            batch=batch,
            units=fleet,
            asset_value=asset_val,
            last_wind_dir_deg=last_wdir,
            seed=seed,
        )
        actions = strat.act(ctx)
        by_id = {u.unit_id: u for u in fleet}
        for act in actions:
            u = by_id.get(act.unit_id)
            if u and u.is_available:
                _move_and_apply(u, act.target_row, act.target_col, act.action_type, batch, supp_dur)
        batch, _ = sim.step(batch, gen)
        cur_s = batch.state[0].cpu().numpy()
        frames.append(cur_s[::2, ::2].astype(int).tolist())
        burning_series.append(int((cur_s == BURNING).sum()))
        burned_series.append(int(((cur_s == BURNING) | (cur_s == BURNED)).sum()))
        unit_frames.append(
            [
                {
                    "id": u.unit_id,
                    "type": u.unit_type,
                    "r": round(u.row / 2.0, 2),
                    "c": round(u.col / 2.0, 2),
                }
                for u in fleet
            ]
        )

    final_s = batch.state[0].cpu().numpy()
    return {
        "world": "synthetic",
        "strategy": strategy,
        "seed": seed,
        "config_hash": config_hash({"strategy": strategy, "seed": seed, "max_steps": max_steps}),
        "elevation": elev[::2, ::2].round(1).tolist(),
        "frames": frames,
        "unit_frames": unit_frames,
        "burning_series": burning_series,
        "burned_series": burned_series,
        "burned_area_ha": float(((final_s == BURNING) | (final_s == BURNED)).sum()),
        "drops_used": sum(u.drops_used for u in fleet),
        "travel_distance_m": round(sum(u.travel_cells for u in fleet) * sim.cell_size_m, 1),
    }


@app.get("/blackout/scenarios")
def blackout_scenarios() -> dict[str, Any]:
    """List Blackout scenarios and available forecast checkpoints."""
    from prometheus.blackout.packets import DEFAULT_RAW_DIR, load_checkpoints

    ck_df = load_checkpoints(DEFAULT_RAW_DIR)
    out: list[dict[str, Any]] = []
    for sid, grp in ck_df.groupby("scenario_id"):
        sid_s = str(sid)
        cutoffs = sorted(int(c) for c in grp["cutoff_step"].tolist())
        has_saved = (REPORTS_DIR / "blind" / sid_s / "manifest.json").exists()
        out.append({"scenario_id": sid_s, "cutoffs": cutoffs, "has_saved_forecasts": has_saved})
    return {"scenarios": out}


@app.get("/blackout/eval")
def blackout_eval() -> dict[str, Any]:
    """Return CAL01 variant evaluation (A2/A3/A4) and organiser-data ignition metrics."""
    cal_p = REPORTS_DIR / "blackout_cal01_eval.json"
    ign_p = REPORTS_DIR / "ignition_given_metrics.json"
    bench_p = REPORTS_DIR / "benchmark_organiser.json"
    return {
        "cal01_eval": json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.exists() else {},
        "ignition_given": json.loads(ign_p.read_text(encoding="utf-8")) if ign_p.exists() else {},
        "benchmark_organiser": json.loads(bench_p.read_text(encoding="utf-8"))
        if bench_p.exists()
        else {},
    }


def _confirmed_reports(scenario_id: str, checkpoint: int) -> tuple[Any, ...]:
    from prometheus.services.blackout import load_confirmed_reports

    log_path = REPORTS_DIR / "confirmed_field_reports.jsonl"
    return load_confirmed_reports(log_path, scenario_id, checkpoint)


def _wind_payload(scenario_id: str, checkpoint: int) -> dict[str, Any] | None:
    """Scenario wind; falls back to the saved report when raw organiser data is absent."""
    from prometheus.services.blackout import scenario_wind

    try:
        wind = scenario_wind(scenario_id, checkpoint)
    except FileNotFoundError:
        return None
    if wind is None:
        return None
    return {"speed_mps": wind.wind_speed_mps, "from_deg": wind.wind_from_deg}


@app.get("/blackout/forecast/{scenario_id}/{checkpoint}")
def blackout_forecast(
    scenario_id: str, checkpoint: CheckpointParam, include_reports: bool = True
) -> dict[str, Any]:
    """Return 64x64 Blackout forecast probabilities, unobserved mask, and source stats.

    Row 0 is the southern edge of the map. Confirmed field reports trigger a live replay; the
    frozen BLIND files on disk are never modified.
    """
    sid = scenario_id.upper()
    npz_p = REPORTS_DIR / "blind" / sid / f"{sid}_step{checkpoint:02d}_forecast.npz"
    cal_eval_p = REPORTS_DIR / "blackout_cal01_eval.json"
    cal_eval = json.loads(cal_eval_p.read_text(encoding="utf-8")) if cal_eval_p.exists() else {}
    sources = cal_eval.get("learned_source_reliability", {})

    reports = _confirmed_reports(sid, checkpoint) if include_reports else ()
    if npz_p.exists() and not reports:
        z = np.load(npz_p)
        p_act = z["p_active_now"]
        p_aff = z["p_affected_now"]
        p_n30 = z["p_new_30"]
        p_n60 = z["p_new_60"]
        p_a30 = z["p_affected_30"]
        p_a60 = z["p_affected_60"]
        unc = z["uncertainty_now"]
        offsets = (
            dict(zip(z["source_offset_ids"].tolist(), z["source_offset_values"].tolist()))
            if "source_offset_ids" in z
            else {}
        )
        obs = z["observed_count"]
    elif sid == "CAL01" or (reports and npz_p.exists()):
        from prometheus.blackout.packets import DEFAULT_RAW_DIR
        from prometheus.services.blackout import compute_forecast

        # Same arguments as the planner uses, so both share one cached forecast.
        fc = compute_forecast(sid, checkpoint, raw_dir=DEFAULT_RAW_DIR, reports=reports)
        p_act, p_aff = fc.p_active_now, fc.p_affected_now
        p_n30, p_n60 = fc.p_new_30, fc.p_new_60
        p_a30, p_a60 = fc.p_affected_30, fc.p_affected_60
        unc, obs = fc.uncertainty_now, fc.observed_count
        offsets = fc.source_offsets
    else:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Forecast not found for {sid} step {checkpoint}. "
                f"Run: python prometheus.py blackout --scenario {sid}"
            ),
        )

    payload: dict[str, Any] = {
        "scenario_id": sid,
        "checkpoint": checkpoint,
        "p_active_now": np.round(p_act, 3).tolist(),
        "p_affected_now": np.round(p_aff, 3).tolist(),
        "p_new_30": np.round(p_n30, 3).tolist(),
        "p_new_60": np.round(p_n60, 3).tolist(),
        "p_affected_30": np.round(p_a30, 3).tolist(),
        "p_affected_60": np.round(p_a60, 3).tolist(),
        "uncertainty_now": np.round(unc, 3).tolist(),
        "observed_count": obs.astype(int).tolist(),
        "source_offsets": {k: round(float(v), 3) for k, v in offsets.items()},
        "wind": _wind_payload(sid, checkpoint),
        "field_reports": [
            {"cell_id": x.cell_id, "state": x.state, "event_step": x.event_step} for x in reports
        ],
        "sources": sources,
        "summary": {
            "expected_active_now_ha": round(float(p_act.sum()), 1),
            "expected_affected_now_ha": round(float(p_aff.sum()), 1),
            "expected_new_30_ha": round(float(p_n30.sum()), 1),
            "expected_new_60_ha": round(float(p_n60.sum()), 1),
            "unobserved_cells": int((obs == 0).sum()),
            "observed_cells": int((obs > 0).sum()),
        },
        "truth_available": False,
    }
    if sid == "CAL01":
        from prometheus.blackout.packets import DEFAULT_RAW_DIR, load_calibration_truth

        truth_all = load_calibration_truth(DEFAULT_RAW_DIR, "CAL01")
        if checkpoint in truth_all:
            payload["truth_available"] = True
            payload["truth_affected_now"] = (
                truth_all[checkpoint]["affected_now"].astype(int).tolist()
            )
            payload["truth_burning_now"] = truth_all[checkpoint]["burning_now"].astype(int).tolist()
    return payload


class FieldReportParseRequest(BaseModel):
    text: str = Field(max_length=2000)


class FieldReportConfirmRequest(BaseModel):
    scenario_id: str = "CAL01"
    raw_text: str = Field(max_length=2000)
    cell_id: str | None = None
    state: str | None = None
    source_id: str | None = None
    direction: str | None = None
    event_step: int | None = Field(None, ge=0, le=72)
    confidence: float | None = Field(None, ge=0, le=1)


@app.post("/reports/parse")
def parse_field_report(req: FieldReportParseRequest) -> dict[str, Any]:
    """Parse a free-text radio message using the shared offline rules parser."""
    from prometheus.reports_reader import parse_report_rules

    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Enter a field message before parsing.")
    return parse_report_rules(req.text).to_dict()


@app.post("/reports/confirm")
def confirm_field_report(req: FieldReportConfirmRequest) -> dict[str, Any]:
    """Log an operator-confirmed field report (never accepted without confirmation)."""
    from datetime import datetime, timezone

    if not req.cell_id or not req.state or req.state == "unknown":
        raise HTTPException(
            status_code=400,
            detail=(
                "Confirmed report requires cell_id and a known state. Fill missing fields first."
            ),
        )
    from prometheus.blackout.packets import cell_id_to_rc
    from prometheus.services.dispatch import VALID_SCENARIOS

    try:
        cell_id_to_rc(req.cell_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Cell '{req.cell_id}' is not on the map. Use C0000 to C4095."
        ) from exc
    if req.state not in REPORT_STATES or req.scenario_id not in VALID_SCENARIOS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"State must be one of {', '.join(sorted(REPORT_STATES))} and the scenario one of "
                f"{', '.join(sorted(VALID_SCENARIOS))}."
            ),
        )
    if req.event_step is None:
        raise HTTPException(
            status_code=400,
            detail="Confirmed report requires event_step (the step when it was observed).",
        )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = REPORTS_DIR / "confirmed_field_reports.jsonl"
    dumped = req.model_dump()
    if dumped.get("available_step") is None and dumped.get("event_step") is not None:
        dumped["available_step"] = dumped["event_step"]
    entry = {
        "confirmed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "operator_confirmed": True,
        **dumped,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"status": "confirmed", "entry": entry}


@app.post("/reports/clear")
def clear_field_reports(scenario_id: str) -> dict[str, Any]:
    """Withdraw a scenario's confirmed reports so its forecast returns to sensor data only."""
    log_path = REPORTS_DIR / "confirmed_field_reports.jsonl"
    if not log_path.exists():
        return {"status": "cleared", "removed": 0}
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = [ln for ln in lines if json.loads(ln).get("scenario_id") != scenario_id.upper()]
    log_path.write_text("".join(f"{ln}\n" for ln in keep), encoding="utf-8")
    return {"status": "cleared", "removed": len(lines) - len(keep)}


@app.get("/blackout/export/{scenario_id}/{checkpoint}/geojson")
def blackout_export_geojson(
    scenario_id: str, checkpoint: CheckpointParam, min_prob: float = 0.25
) -> dict[str, Any]:
    """Export Blackout forecast cells above ``min_prob`` as a local GeoJSON FeatureCollection."""
    fc = blackout_forecast(scenario_id, checkpoint)
    features: list[dict[str, Any]] = []
    p_aff = fc["p_affected_now"]
    p_n60 = fc["p_new_60"]
    obs = fc["observed_count"]
    for r in range(64):
        for c in range(64):
            pa = float(p_aff[r][c])
            pn = float(p_n60[r][c])
            if pa < min_prob and pn < min_prob:
                continue
            x0, y0 = c * 100.0, r * 100.0
            x1, y1 = x0 + 100.0, y0 + 100.0
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
                    },
                    "properties": {
                        "cell_id": f"C{r * 64 + c:04d}",
                        "scenario_id": fc["scenario_id"],
                        "checkpoint": checkpoint,
                        "p_affected_now": pa,
                        "p_new_60": pn,
                        "observed_count": int(obs[r][c]),
                    },
                }
            )
    return {
        "type": "FeatureCollection",
        "properties": {
            "scenario_id": fc["scenario_id"],
            "checkpoint": checkpoint,
            "units": "local_meters_100m_grid",
        },
        "features": features,
    }


@app.get("/blackout/plan/{scenario_id}/{checkpoint}")
def blackout_plan(
    scenario_id: str, checkpoint: CheckpointParam, strategy: str = "O4"
) -> dict[str, Any]:
    """Generate organiser U1-U6 dispatch orders from Blackout forecast probabilities."""
    from prometheus.services.dispatch import plan_organiser_dispatch

    try:
        return plan_organiser_dispatch(
            scenario_id=scenario_id,
            checkpoint=checkpoint,
            strategy=strategy,
            reports=_confirmed_reports(scenario_id.upper(), checkpoint),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/reports/{report_id}", response_class=HTMLResponse)
def get_report(report_id: str) -> HTMLResponse:
    candidate = REPORTS_DIR / f"{Path(report_id).name}.html"
    if not candidate.exists():
        candidate = REPORTS_DIR / "mission_report.html"
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return HTMLResponse(content=candidate.read_text(encoding="utf-8"))


if WEB_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIST_DIR), html=True), name="web")
