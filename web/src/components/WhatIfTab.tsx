import { useEffect, useRef, useState } from "react";
import { drawGrid } from "./gridCanvas";

interface WhatIfRes {
  burned_area_ci: { mean: number; ci_low: number; ci_high: number };
  config_hash: string;
  prob_grid_downsampled: number[][];
  replan_marker_step: number;
  unit_explanations: {
    unit_id: string;
    action_type: string;
    target: [number, number];
    threat: number;
    travel_cost: number;
    reason: string;
  }[];
  firebreak_cells: [number, number][];
}

export function WhatIfTab() {
  const [wind, setWind] = useState(6.0);
  const [windDir, setWindDir] = useState(225);
  const [moist, setMoist] = useState(0.12);
  const [res, setRes] = useState<WhatIfRes | null>(null);
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const id = window.setTimeout(() => {
      void fetch("/whatif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          wind_speed_mps: wind,
          wind_dir_from_deg: windDir,
          fuel_moisture: moist,
          n_ensemble: 6,
          max_steps: 20,
        }),
      })
        .then((r) => r.json())
        .then(setRes)
        .catch(() => {});
    }, 180);
    return () => window.clearTimeout(id);
  }, [wind, windDir, moist]);

  useEffect(() => {
    if (res) {
      drawGrid(ref.current, res.prob_grid_downsampled, undefined, "prob", undefined, res.firebreak_cells);
    }
  }, [res]);

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">What-If & Explainable Dispatch</h2>
          <p className="page-desc">
            Change wind and fuel moisture on a generated landscape (synthetic) and see the fire and the crew plan respond.
          </p>
        </div>
      </div>

      <div className="card">
        <div className="split-sim">
          <div>
            <div className="canvas-frame">
              <canvas ref={ref} className="sim-canvas" />
            </div>
            <div className="legend">
              <span className="legend-item"><span className="swatch" style={{ background: "#171d24", border: "1px solid var(--border-strong)" }} /> Low risk</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#ff4d1c" }} /> High risk</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#00c2d1" }} /> Planned Firebreak</span>
            </div>
          </div>

          <div>
            <div className="slider-group">
              <div className="slider-label"><span>Wind Speed</span><span className="mono">{wind.toFixed(1)} m/s</span></div>
              <input type="range" min={0} max={14} step={0.5} value={wind} onChange={(e) => setWind(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Wind From Direction</span><span className="mono">{windDir}°</span></div>
              <input type="range" min={0} max={355} step={5} value={windDir} onChange={(e) => setWindDir(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Fuel Moisture</span><span className="mono">{moist.toFixed(2)}</span></div>
              <input type="range" min={0.04} max={0.35} step={0.01} value={moist} onChange={(e) => setMoist(Number(e.target.value))} />
            </div>

            {res && (
              <>
                <div className="grid-kpi" style={{ marginTop: 14, gridTemplateColumns: "repeat(2, 1fr)" }}>
                  <div className="kpi-card">
                    <div className="kpi-label">Expected Burned</div>
                    <div className="kpi-value">{res.burned_area_ci.mean.toFixed(0)} ha</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">95% Range</div>
                    <div className="kpi-value" style={{ fontSize: 16, paddingTop: 4 }}>
                      {res.burned_area_ci.ci_low.toFixed(0)}–{res.burned_area_ci.ci_high.toFixed(0)} ha
                    </div>
                  </div>
                </div>

                {res.unit_explanations?.length > 0 && (
                  <div className="table-wrap" style={{ marginTop: 12 }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Unit</th>
                          <th>Action</th>
                          <th>Target</th>
                          <th>Reason</th>
                        </tr>
                      </thead>
                      <tbody>
                        {res.unit_explanations.map((u) => (
                          <tr key={u.unit_id}>
                            <td className="mono"><strong>{u.unit_id}</strong></td>
                            <td><span className="pill pill-neutral">{u.action_type}</span></td>
                            <td className="mono">({u.target[0]}, {u.target[1]})</td>
                            <td style={{ fontSize: 12 }}>{u.reason}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
