"""Unified Prometheus CLI calling the same service layer as the FastAPI server.

Every command supports ``--help``, ``--json``, and readable errors that say how
to fix the problem.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"


def _emit(payload: dict[str, Any], as_json: bool, text: str | None = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    elif text is not None:
        print(text)
    else:
        print(json.dumps(payload, indent=2))


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _write_forecast_csv(path: Path, scenario_id: str, fc: Any) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario_id",
                "cutoff_step",
                "cell_id",
                "p_active_now",
                "p_affected_now",
                "p_active_30",
                "p_active_60",
                "p_affected_30",
                "p_affected_60",
                "p_new_30",
                "p_new_60",
                "observed_count",
            ]
        )
        for r in range(64):
            for c in range(64):
                writer.writerow(
                    [
                        scenario_id,
                        fc.checkpoint,
                        f"C{r * 64 + c:04d}",
                        round(float(fc.p_active_now[r, c]), 5),
                        round(float(fc.p_affected_now[r, c]), 5),
                        round(float(fc.p_active_30[r, c]), 5),
                        round(float(fc.p_active_60[r, c]), 5),
                        round(float(fc.p_affected_30[r, c]), 5),
                        round(float(fc.p_affected_60[r, c]), 5),
                        round(float(fc.p_new_30[r, c]), 5),
                        round(float(fc.p_new_60[r, c]), 5),
                        int(fc.observed_count[r, c]),
                    ]
                )


def cmd_doctor(args: argparse.Namespace) -> int:
    checks = {
        "python": sys.version.split()[0],
        "data/01_raw": (ROOT / "data/01_raw/thermal_packets.csv").exists(),
        "configs/cal01_fit.yaml": (ROOT / "configs/cal01_fit.yaml").exists(),
        "reports/ignition_given_mlp.pt": (ROOT / "reports/ignition_given_mlp.pt").exists(),
        "reports/ignition_mlp.pt": (ROOT / "reports/ignition_mlp.pt").exists(),
        "reports/spread_residual_unet.pt": (ROOT / "reports/spread_residual_unet.pt").exists(),
        "web/dist": (ROOT / "web/dist").exists(),
    }
    missing = [k for k, v in checks.items() if v is False]
    fixes = []
    if "data/01_raw" in missing:
        fixes.append("Extract the organiser dataset zip into data/01_raw/.")
    if "web/dist" in missing:
        fixes.append("Run: cd web && npm install && npm run build")
    if "reports/ignition_given_mlp.pt" in missing:
        fixes.append("Run: python prometheus.py train ignition_given")
    payload = {"ok": len(missing) == 0, "checks": checks, "fixes": fixes}
    _emit(payload, args.json)
    return 0 if payload["ok"] else 1


def cmd_setup(args: argparse.Namespace) -> int:
    payload = {
        "steps": [
            "uv sync --extra ml --extra dev",
            "cd web && npm install && npm run build",
            "python prometheus.py doctor",
        ],
        "note": (
            "Offline after initial install. "
            "For report reader adapter, pass --with-reader once approved."
        ),
    }
    _emit(payload, args.json, "\n".join(payload["steps"]))
    return 0


def _launch_server(host: str, port: int, no_browser: bool) -> int:
    url = f"http://{host}:{port}"
    print(f"Starting Prometheus at {url}")
    if not no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "--app-dir",
        str(SRC),
        "prometheus.api.app:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    return subprocess.call(cmd, cwd=ROOT, env=env)


def cmd_start(args: argparse.Namespace) -> int:
    return _launch_server(args.host, args.port, args.no_browser)


def cmd_gui(args: argparse.Namespace) -> int:
    return _launch_server(args.host, args.port, args.no_browser)


def cmd_demo(args: argparse.Namespace) -> int:
    if not (ROOT / "web/dist").exists():
        msg = "Built web UI missing (web/dist). Run: cd web && npm install && npm run build"
        _emit({"ok": False, "error": msg}, args.json, msg)
        return 1
    return _launch_server(args.host, args.port, args.no_browser)


def cmd_blackout(args: argparse.Namespace) -> int:
    import hashlib

    from prometheus.blackout.packets import load_checkpoints, load_scenarios
    from prometheus.services.blackout import (
        _stream,
        compute_forecast,
        estimator_options,
        source_reliability,
    )
    from prometheus.simulation.engine import load_sim_config

    scenario_id = str(args.scenario).upper()
    raw_dir = Path(args.raw_dir)
    sim_cfg_path = Path(args.config)
    out_dir = Path(args.out_dir) / scenario_id

    scenarios = load_scenarios(raw_dir)
    match = scenarios[scenarios["scenario_id"].str.upper() == scenario_id]
    if match.empty:
        msg = f"Scenario '{scenario_id}' not found in {raw_dir / 'scenario_catalog.csv'}."
        _emit({"ok": False, "error": msg}, args.json, msg)
        return 1
    ignition_cell = str(match.iloc[0]["initial_ignition_cell"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ck_df = load_checkpoints(raw_dir, scenario_id)
    if args.checkpoints:
        cutoffs = [int(x.strip()) for x in args.checkpoints.split(",") if x.strip()]
    else:
        cutoffs = [int(x) for x in ck_df["cutoff_step"].tolist()]

    variant = str(args.variant).upper()
    cfg = load_sim_config(sim_cfg_path)
    n_members = int(args.n_members or cfg.get("estimator", {}).get("n_members", 128))
    cfg_sha = hashlib.sha256(sim_cfg_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
    rel = source_reliability(variant, raw_dir)
    stream = _stream(scenario_id, raw_dir)

    checkpoint_summaries: dict[str, Any] = {}
    for ck in cutoffs:
        fc = compute_forecast(
            scenario_id,
            ck,
            raw_dir=raw_dir,
            config_path=sim_cfg_path,
            n_members=n_members,
            seed=int(args.seed),
            variant=variant,
        )
        npz_path = out_dir / f"{scenario_id}_step{ck:02d}_forecast.npz"
        csv_path = out_dir / f"{scenario_id}_step{ck:02d}_forecast.csv"
        np.savez_compressed(
            npz_path,
            p_active_now=fc.p_active_now,
            p_affected_now=fc.p_affected_now,
            p_active_30=fc.p_active_30,
            p_active_60=fc.p_active_60,
            p_affected_30=fc.p_affected_30,
            p_affected_60=fc.p_affected_60,
            p_new_30=fc.p_new_30,
            p_new_60=fc.p_new_60,
            uncertainty_now=fc.uncertainty_now,
            observed_count=fc.observed_count,
            last_seen_step=fc.last_seen_step,
            source_offset_ids=np.array(sorted(fc.source_offsets), dtype="U16"),
            source_offset_values=np.array([v for _, v in sorted(fc.source_offsets.items())]),
        )
        _write_forecast_csv(csv_path, scenario_id, fc)
        checkpoint_summaries[str(ck)] = {
            **fc.to_summary_dict(),
            "npz": str(npz_path.as_posix()),
            "csv": str(csv_path.as_posix()),
            "n_packets_used": len(fc.packet_ids_used),
            "packet_ids_sample": fc.packet_ids_used[:20],
            "flag_counts": fc.flag_summary.get("flag_counts", {}),
        }

    manifest = {
        "scenario_id": scenario_id,
        "version": "v5_local_filter",
        "variant": variant,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "sim_config": str(sim_cfg_path.as_posix()),
        "config_hash": cfg_sha,
        "raw_dir": str(raw_dir.as_posix()),
        "seed": int(args.seed),
        "n_members": n_members,
        "prob_floor": 0.01,
        "estimator_options": estimator_options(cfg, variant),
        "ignition_cell": ignition_cell,
        "cutoffs": cutoffs,
        "source_reliability": {k: v.to_dict() for k, v in rel.items()},
        "duplicates_removed": stream.duplicates_removed,
        "checkpoints": checkpoint_summaries,
        "note": (
            "Frozen v5 run: learned spread kernel, local particle filter, live source fault "
            "correction (A6). Earlier runs are kept in archive/blind_v1..v4/."
        ),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _emit(
        manifest,
        args.json,
        f"Saved Blackout run for {scenario_id} -> {out_dir}\nManifest: {manifest_path}",
    )
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    from prometheus.services.dispatch import plan_organiser_dispatch

    try:
        payload = plan_organiser_dispatch(
            scenario_id=args.scenario,
            checkpoint=int(args.step),
            strategy=args.strategy,
        )
    except (ValueError, FileNotFoundError) as exc:
        msg = str(exc)
        _emit({"ok": False, "error": msg}, args.json, msg)
        return 1

    lines = [
        f"{o['unit_id']} ({o['start_cell']} -> {o['target_cell']}): "
        f"{o['action_type']} — {o['reason']}"
        for o in payload["orders"]
    ]
    _emit(payload, args.json, "\n".join(lines) if lines else "No orders recommended.")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from prometheus.scenarios.adapter import profile_scenario_file

    p = Path(args.path)
    if not p.exists():
        msg = f"File not found: {p}. Check the path and try again."
        _emit({"ok": False, "error": msg}, args.json, msg)
        return 1
    prof = profile_scenario_file(p)
    _emit(prof.to_dict(), args.json)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    if args.run:
        from prometheus.blackout.evaluate import evaluate_cal01_variants

        evaluate_cal01_variants(workers=args.workers)
    cal_p = ROOT / "reports/blackout_cal01_eval.json"
    ign_p = ROOT / "reports/ignition_given_metrics.json"
    bench_p = ROOT / "reports/benchmark_organiser.json"
    payload = {
        "cal01_eval": json.loads(cal_p.read_text(encoding="utf-8")) if cal_p.exists() else {},
        "ignition_given": json.loads(ign_p.read_text(encoding="utf-8")) if ign_p.exists() else {},
        "benchmark_organiser": json.loads(bench_p.read_text(encoding="utf-8"))
        if bench_p.exists()
        else {},
    }
    _emit(payload, args.json)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    target = args.model.lower()
    if target == "ignition_given":
        return subprocess.call([sys.executable, "scripts/train_ignition_given.py"], cwd=ROOT)
    if target == "ignition":
        return subprocess.call([sys.executable, "scripts/train_ignition.py"], cwd=ROOT)
    if target == "spread":
        return subprocess.call([sys.executable, "scripts/train_spread.py"], cwd=ROOT)
    msg = f"Unknown model '{args.model}'. Expected one of: ignition_given, ignition, spread."
    _emit({"ok": False, "error": msg}, args.json, msg)
    return 1


def cmd_report(args: argparse.Namespace) -> int:
    candidate = ROOT / "reports" / f"{Path(args.run).name}.html"
    if not candidate.exists():
        msg = f"Report not found: {candidate}. Run a mission/scenario analysis first."
        _emit({"ok": False, "error": msg}, args.json, msg)
        return 1
    payload = {
        "run": args.run,
        "path": str(candidate.as_posix()),
        "bytes": candidate.stat().st_size,
    }
    _emit(payload, args.json, f"Report ready: {candidate}")
    return 0


def cmd_data_report(args: argparse.Namespace) -> int:
    from prometheus.monitoring.packet_quality import build_packet_quality_report

    payload = build_packet_quality_report(args.raw_dir)
    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _emit(payload, args.json, f"Saved data quality and drift report -> {out}")
    return 0


def cmd_parse_report(args: argparse.Namespace) -> int:
    from prometheus.reports_reader.rules import parse_report_rules

    parsed = parse_report_rules(args.text)
    _emit(parsed.to_dict(), args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prometheus unified offline CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_json(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")

    p_su = sub.add_parser("setup", help="Show environment setup steps.")
    _add_json(p_su)
    p_su.set_defaults(func=cmd_setup)

    p_doc = sub.add_parser("doctor", help="Check Python, data, checkpoints, and web build.")
    _add_json(p_doc)
    p_doc.set_defaults(func=cmd_doctor)

    for name, fn, help_txt in (
        ("start", cmd_start, "Start local FastAPI server."),
        ("gui", cmd_gui, "Open the local web interface."),
        ("demo", cmd_demo, "Open the sample incident in the local interface."),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--no-browser", action="store_true")
        _add_json(p)
        p.set_defaults(func=fn)

    p_imp = sub.add_parser("import", help="Load and profile a scenario dataset file.")
    p_imp.add_argument("path")
    _add_json(p_imp)
    p_imp.set_defaults(func=cmd_import)

    p_bo = sub.add_parser("blackout", help="Run frozen Blackout estimator on a scenario.")
    p_bo.add_argument("--scenario", required=True)
    p_bo.add_argument("--raw-dir", default="data/01_raw")
    p_bo.add_argument("--config", default="configs/cal01_fit.yaml")
    p_bo.add_argument("--out-dir", default="reports/blind")
    p_bo.add_argument("--n-members", type=int, default=0, help="0 = use config")
    p_bo.add_argument("--variant", default="A6", choices=["A3", "A4", "A5", "A6"])
    p_bo.add_argument("--seed", type=int, default=42)
    p_bo.add_argument("--checkpoints", default="")
    _add_json(p_bo)
    p_bo.set_defaults(func=cmd_blackout)

    p_pl = sub.add_parser("plan", help="Print recommended dispatch orders with reasons.")
    p_pl.add_argument("--scenario", default="CAL01")
    p_pl.add_argument("--step", type=int, default=0)
    p_pl.add_argument("--strategy", default="O4")
    p_pl.add_argument("--seed", type=int, default=42)
    _add_json(p_pl)
    p_pl.set_defaults(func=cmd_plan)

    p_ev = sub.add_parser("evaluate", help="Show, or with --run recompute, ablation metrics.")
    p_ev.add_argument("--run", action="store_true", help="Recompute the CAL01 ablation first.")
    p_ev.add_argument("--workers", type=int, default=6)
    _add_json(p_ev)
    p_ev.set_defaults(func=cmd_evaluate)

    p_tr = sub.add_parser("train", help="Retrain a model (ignition_given, ignition, spread).")
    p_tr.add_argument("model")
    _add_json(p_tr)
    p_tr.set_defaults(func=cmd_train)

    p_rp = sub.add_parser("report", help="Locate a saved HTML handover report.")
    p_rp.add_argument("run")
    _add_json(p_rp)
    p_rp.set_defaults(func=cmd_report)

    p_dr = sub.add_parser("data-report", help="Report packet defects and drift per scenario.")
    p_dr.add_argument("--raw-dir", default="data/01_raw")
    p_dr.add_argument("--out", default="reports/data_quality.json")
    _add_json(p_dr)
    p_dr.set_defaults(func=cmd_data_report)

    p_pr = sub.add_parser("parse-report", help="Parse a free-text radio message (rules parser).")
    p_pr.add_argument("text")
    _add_json(p_pr)
    p_pr.set_defaults(func=cmd_parse_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
