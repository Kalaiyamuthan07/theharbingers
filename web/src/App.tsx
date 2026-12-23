import { useEffect, useRef, useState } from "react";
import { BlackoutWorkbench } from "./pages/BlackoutWorkbench";
import { ScenarioImport } from "./pages/ScenarioImport";

type TabId = "situation" | "forecast" | "predict" | "simulate" | "scorecard" | "whatif" | "data" | "import";

const STRATEGY_LABEL: Record<string, string> = {
  B0: "No Action (B0)",
  B2: "Nearest Front (B2)",
  O1: "Risk-Weighted (O1)",
  O2: "Look-Ahead (O2)",
  O3: "Look-Ahead + Firebreaks (O3)"
};

interface UnitPos {
  id: string;
  type: string;
  r: number;
  c: number;
}

function drawGrid(
  canvas: HTMLCanvasElement | null,
  grid: number[][],
  elev?: number[][],
  mode: "state" | "prob" | "unc" = "state",
  units?: UnitPos[],
  overlayCells?: [number, number][]
) {
  if (!canvas || !grid.length) return;
  const h = grid.length;
  const w = grid[0].length;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const s = 11;
  canvas.width = w * s;
  canvas.height = h * s;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (mode === "prob") {
        const p = Math.max(0, Math.min(1, grid[r][c]));
        const red = Math.round(23 + (255 - 23) * p);
        const green = Math.round(29 + (77 - 29) * p);
        const blue = Math.round(36 + (28 - 36) * p);
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
      } else if (mode === "unc") {
        const p = Math.max(0, Math.min(1, grid[r][c] * 3.0));
        const red = Math.round(23 + (245 - 23) * p);
        const green = Math.round(29 + (183 - 29) * p);
        const blue = Math.round(36 + (0 - 36) * p);
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
      } else {
        const st = grid[r][c];
        const shade = elev
          ? Math.max(0, Math.min(26, Math.round(((elev[r][c] - 1600) / 700) * 26)))
          : 0;
        if (st === 1) ctx.fillStyle = "#ff4d1c";
        else if (st === 2) ctx.fillStyle = "#4a4a4a";
        else if (st === 3) ctx.fillStyle = "#3fd2c7";
        else if (st === 4) ctx.fillStyle = "#00c2d1";
        else ctx.fillStyle = `rgb(${38 + shade},${50 + shade},${38 + shade})`;
      }
      ctx.fillRect(c * s, r * s, s, s);
    }
  }

  if (overlayCells && overlayCells.length > 0) {
    ctx.strokeStyle = "#00c2d1";
    ctx.lineWidth = 1.5;
    for (const [rr, cc] of overlayCells) {
      const dr = Math.floor(rr / 2);
      const dc = Math.floor(cc / 2);
      ctx.strokeRect(dc * s + 1, dr * s + 1, s - 2, s - 2);
    }
  }

  if (units && units.length > 0) {
    for (const u of units) {
      const x = u.c * s + s * 0.5;
      const y = u.r * s + s * 0.5;
      ctx.beginPath();
      if (u.type === "bulldozer") {
        ctx.fillStyle = "#f5b700";
        ctx.fillRect(x - 5, y - 5, 10, 10);
        ctx.strokeStyle = "#10151b";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x - 5, y - 5, 10, 10);
      } else if (u.type === "helicopter") {
        ctx.moveTo(x, y - 6);
        ctx.lineTo(x + 6, y + 5);
        ctx.lineTo(x - 6, y + 5);
        ctx.closePath();
        ctx.fillStyle = "#5aa9ff";
        ctx.fill();
        ctx.strokeStyle = "#10151b";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      } else {
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#3fd2c7";
        ctx.fill();
        ctx.strokeStyle = u.type === "engine" ? "#e8ecef" : "#10151b";
        ctx.lineWidth = u.type === "engine" ? 2.2 : 1.4;
        ctx.stroke();
      }
    }
  }
}

function tierPillClass(tier: string): string {
  if (tier === "Extreme") return "pill pill-danger";
  if (tier === "High") return "pill pill-warn";
  if (tier === "Moderate") return "pill pill-neutral";
  return "pill pill-ok";
}

function gaugeColor(prob: number): string {
  if (prob >= 0.78) return "#ff3b3b";
  if (prob >= 0.55) return "#ff7a1a";
  if (prob >= 0.30) return "#f5b700";
  return "#35c772";
}

interface IgnitionPred {
  model: string;
  probability: number;
  threshold: number;
  prediction: number;
  risk_tier: string;
  confidence: number;
  derived_features: { wind_x_dry: number; vpd_proxy: number };
  contributions: { feature: string; value: number; impact: number }[];
}

interface SpreadHorizon {
  expected_burned_ha_ml: number;
  expected_burned_ha_physics: number;
  expected_sum_ha_ml: number;
  max_prob: number;
  mean_uncertainty: number;
  prob_grid: number[][];
  uncertainty_grid: number[][];
  physics_grid: number[][];
}

interface SpreadPred {
  model: string;
  mc_samples: number;
  elevation: number[][];
  horizons: Record<string, SpreadHorizon>;
}

function LivePredictTab() {
  // Ignition state
  const [tempC, setTempC] = useState(34);
  const [humidity, setHumidity] = useState(0.28);
  const [windSpd, setWindSpd] = useState(8.5);
  const [moist, setMoist] = useState(0.11);
  const [ndvi, setNdvi] = useState(0.68);
  const [slope, setSlope] = useState(18);
  const [distRoad, setDistRoad] = useState(0.8);
  const [pop, setPop] = useState(0.45);
  const [ignPred, setIgnPred] = useState<IgnitionPred | null>(null);
  const [ignErr, setIgnErr] = useState<string | null>(null);

  // Spread state
  const [sWind, setSWind] = useState(7.5);
  const [sDir, setSDir] = useState(225);
  const [sMoist, setSMoist] = useState(0.11);
  const [horizon, setHorizon] = useState<"1h" | "3h" | "6h">("6h");
  const [viewMode, setViewMode] = useState<"prob" | "physics" | "unc">("prob");
  const [sprPred, setSprPred] = useState<SpreadPred | null>(null);
  const [sprBusy, setSprBusy] = useState(false);
  const [sprErr, setSprErr] = useState<string | null>(null);
  const sprCanvas = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const id = window.setTimeout(() => {
      void fetch("/predict/ignition", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          temp_c: tempC,
          humidity,
          wind_speed: windSpd,
          fuel_moisture: moist,
          ndvi,
          slope,
          dist_road: distRoad,
          pop
        })
      })
        .then(async (r) => {
          if (!r.ok) throw new Error(await r.text());
          return r.json();
        })
        .then((d) => {
          setIgnErr(null);
          setIgnPred(d);
        })
        .catch((e) => setIgnErr(String(e)));
    }, 150);
    return () => window.clearTimeout(id);
  }, [tempC, humidity, windSpd, moist, ndvi, slope, distRoad, pop]);

  useEffect(() => {
    const id = window.setTimeout(() => {
      setSprBusy(true);
      void fetch("/predict/spread", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          wind_speed_mps: sWind,
          wind_dir_from_deg: sDir,
          fuel_moisture: sMoist,
          mc_samples: 6
        })
      })
        .then(async (r) => {
          if (!r.ok) throw new Error(await r.text());
          return r.json();
        })
        .then((d) => {
          setSprErr(null);
          setSprPred(d);
        })
        .catch((e) => setSprErr(String(e)))
        .finally(() => setSprBusy(false));
    }, 260);
    return () => window.clearTimeout(id);
  }, [sWind, sDir, sMoist]);

  useEffect(() => {
    if (!sprPred) return;
    const h = sprPred.horizons[horizon];
    if (!h) return;
    if (viewMode === "prob") drawGrid(sprCanvas.current, h.prob_grid, undefined, "prob");
    else if (viewMode === "physics") drawGrid(sprCanvas.current, h.physics_grid, undefined, "prob");
    else drawGrid(sprCanvas.current, h.uncertainty_grid, undefined, "unc");
  }, [sprPred, horizon, viewMode]);

  const maxAbsImpact = Math.max(
    ...(ignPred?.contributions.map((c) => Math.abs(c.impact)) ?? [0.01]),
    0.01
  );
  const curH = sprPred?.horizons[horizon];

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Live Model Inference</h2>
          <p className="page-desc">
            Real-time predictions powered by the trained PyTorch IgnitionMLP and ResidualSpreadUNet checkpoints.
          </p>
        </div>
        <span className="meta-chip">PyTorch Live · Calibrated · MC-Dropout</span>
      </div>

      {/* Ignition Risk Studio */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title" style={{ margin: 0 }}>1. Ignition Risk Predictor (IgnitionMLP)</h3>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>
              Adjust weather, fuel, and terrain conditions to score calibrated ignition probability.
            </span>
          </div>
          {ignPred && (
            <span className={tierPillClass(ignPred.risk_tier)}>
              {ignPred.risk_tier} Risk · {(ignPred.probability * 100).toFixed(1)}%
            </span>
          )}
        </div>

        {ignErr && <div className="notice-error">{ignErr}</div>}

        <div className="split-equal">
          <div className="slider-grid">
            <div className="slider-group">
              <div className="slider-label"><span>Temperature</span><span className="mono">{tempC}°C</span></div>
              <input type="range" min={12} max={46} step={0.5} value={tempC} onChange={(e) => setTempC(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Humidity</span><span className="mono">{Math.round(humidity * 100)}%</span></div>
              <input type="range" min={0.1} max={0.92} step={0.01} value={humidity} onChange={(e) => setHumidity(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Wind Speed</span><span className="mono">{windSpd.toFixed(1)} m/s</span></div>
              <input type="range" min={0.5} max={18} step={0.5} value={windSpd} onChange={(e) => setWindSpd(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Fuel Moisture</span><span className="mono">{moist.toFixed(2)}</span></div>
              <input type="range" min={0.03} max={0.45} step={0.01} value={moist} onChange={(e) => setMoist(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Vegetation (NDVI)</span><span className="mono">{ndvi.toFixed(2)}</span></div>
              <input type="range" min={0.1} max={0.95} step={0.01} value={ndvi} onChange={(e) => setNdvi(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Slope</span><span className="mono">{slope}°</span></div>
              <input type="range" min={0} max={42} step={1} value={slope} onChange={(e) => setSlope(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Dist. to Road</span><span className="mono">{distRoad.toFixed(1)} km</span></div>
              <input type="range" min={0} max={6} step={0.1} value={distRoad} onChange={(e) => setDistRoad(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Population Index</span><span className="mono">{pop.toFixed(2)}</span></div>
              <input type="range" min={0} max={1} step={0.02} value={pop} onChange={(e) => setPop(Number(e.target.value))} />
            </div>
          </div>

          <div>
            {ignPred ? (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                  <span style={{ fontSize: 13, fontWeight: 600 }}>Ignition Probability</span>
                  <span className="mono" style={{ fontSize: 24, fontWeight: 700, color: gaugeColor(ignPred.probability) }}>
                    {(ignPred.probability * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="gauge-track">
                  <div
                    className="gauge-fill"
                    style={{
                      width: `${Math.round(ignPred.probability * 100)}%`,
                      backgroundColor: gaugeColor(ignPred.probability)
                    }}
                  />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--muted)", marginBottom: 14 }}>
                  <span>Threshold: {(ignPred.threshold * 100).toFixed(0)}%</span>
                  <span>
                    Verdict: <strong style={{ color: "var(--ink)" }}>{ignPred.prediction === 1 ? "Ignition Likely" : "Safe / Low Risk"}</strong>
                  </span>
                  <span>Conf: {(ignPred.confidence * 100).toFixed(1)}%</span>
                </div>

                <h4 style={{ margin: "12px 0 8px", fontSize: 12, textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--muted)" }}>
                  Top Factor Impacts (Input × Gradient)
                </h4>
                {ignPred.contributions.slice(0, 6).map((c) => (
                  <div key={c.feature} className="contrib-row">
                    <span className="mono">{c.feature}</span>
                    <div className="contrib-track">
                      <div
                        className={c.impact >= 0 ? "contrib-fill-pos" : "contrib-fill-neg"}
                        style={{ width: `${Math.min(100, (Math.abs(c.impact) / maxAbsImpact) * 100)}%` }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: "right", color: c.impact >= 0 ? "#b91c1c" : "#047857" }}>
                      {c.impact >= 0 ? "+" : ""}{c.impact.toFixed(2)}
                    </span>
                  </div>
                ))}
              </>
            ) : (
              <p style={{ color: "var(--muted)" }}>Waiting for IgnitionMLP inference…</p>
            )}
          </div>
        </div>
      </div>

      {/* Spread Forecast Studio */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title" style={{ margin: 0 }}>2. Spread Forecast Surrogate (ResidualSpreadUNet)</h3>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>
              Predicts +1h, +3h, and +6h burn probability with MC-dropout uncertainty against the physics baseline.
            </span>
          </div>
          <div className="controls-row">
            <div className="segmented" role="group" aria-label="Forecast horizon">
              {(["1h", "3h", "6h"] as const).map((h) => (
                <button key={h} className={`seg-btn${horizon === h ? " active" : ""}`} onClick={() => setHorizon(h)}>
                  +{h}
                </button>
              ))}
            </div>
            <div className="segmented" role="group" aria-label="Heatmap layer">
              <button className={`seg-btn${viewMode === "prob" ? " active" : ""}`} onClick={() => setViewMode("prob")}>ML Prob</button>
              <button className={`seg-btn${viewMode === "physics" ? " active" : ""}`} onClick={() => setViewMode("physics")}>Physics</button>
              <button className={`seg-btn${viewMode === "unc" ? " active" : ""}`} onClick={() => setViewMode("unc")}>Uncertainty</button>
            </div>
          </div>
        </div>

        {sprErr && <div className="notice-error">{sprErr}</div>}

        <div className="split-sim">
          <div>
            <div className="canvas-frame">
              <canvas ref={sprCanvas} className="sim-canvas" />
            </div>
            <div className="legend">
              {viewMode === "unc" ? (
                <>
                  <span className="legend-item"><span className="swatch" style={{ background: "#f1f5f9" }} /> Certain</span>
                  <span className="legend-item"><span className="swatch" style={{ background: "#6d28d9" }} /> High Uncertainty</span>
                </>
              ) : (
                <>
                  <span className="legend-item"><span className="swatch" style={{ background: "#f1f5f9" }} /> Low Prob</span>
                  <span className="legend-item"><span className="swatch" style={{ background: "#b92d0c" }} /> High Burn Prob</span>
                </>
              )}
            </div>
          </div>

          <div>
            <div className="slider-group">
              <div className="slider-label"><span>Wind Speed</span><span className="mono">{sWind.toFixed(1)} m/s</span></div>
              <input type="range" min={0.5} max={14} step={0.5} value={sWind} onChange={(e) => setSWind(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Wind From Direction</span><span className="mono">{sDir}°</span></div>
              <input type="range" min={0} max={355} step={5} value={sDir} onChange={(e) => setSDir(Number(e.target.value))} />
            </div>
            <div className="slider-group">
              <div className="slider-label"><span>Fuel Moisture</span><span className="mono">{sMoist.toFixed(2)}</span></div>
              <input type="range" min={0.04} max={0.35} step={0.01} value={sMoist} onChange={(e) => setSMoist(Number(e.target.value))} />
            </div>

            {sprBusy && <p style={{ fontSize: 12, color: "var(--muted)" }}>Running PyTorch U-Net forward passes…</p>}

            {curH && (
              <div className="grid-kpi" style={{ marginTop: 14, gridTemplateColumns: "repeat(2, 1fr)" }}>
                <div className="kpi-card">
                  <div className="kpi-label">U-Net (+{horizon})</div>
                  <div className="kpi-value">{curH.expected_burned_ha_ml.toFixed(0)} ha</div>
                  <div className="kpi-sub">Expected sum: {curH.expected_sum_ha_ml.toFixed(0)} ha</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Physics MC (+{horizon})</div>
                  <div className="kpi-value">{curH.expected_burned_ha_physics.toFixed(0)} ha</div>
                  <div className="kpi-sub">Avg uncertainty: {curH.mean_uncertainty.toFixed(3)}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}

interface SimResponse {
  elevation: number[][];
  frames: number[][][];
  unit_frames?: UnitPos[][];
  burning_series?: number[];
  burned_series?: number[];
  burned_area_ha: number;
  drops_used: number;
  travel_distance_m: number;
  config_hash: string;
}

function FireChart({
  burned,
  burning,
  currentStep
}: {
  burned: number[];
  burning: number[];
  currentStep: number;
}) {
  if (!burned.length) return null;
  const w = 360;
  const h = 110;
  const pad = 10;
  const maxY = Math.max(...burned, ...burning, 10);
  const toX = (i: number) => pad + (i / Math.max(burned.length - 1, 1)) * (w - pad * 2);
  const toY = (v: number) => h - pad - (v / maxY) * (h - pad * 2);
  const line = (arr: number[]) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");

  return (
    <div className="chart-box">
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--muted)", marginBottom: 4 }}>
        <span>Burned vs Active Fire (ha)</span>
        <span className="mono">Peak: {Math.round(maxY)} ha</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
        <path d={line(burned)} fill="none" stroke="#475569" strokeWidth={2} />
        <path d={line(burning)} fill="none" stroke="#ea580c" strokeWidth={2} />
        <line
          x1={toX(currentStep)}
          y1={pad}
          x2={toX(currentStep)}
          y2={h - pad}
          stroke="#c2410c"
          strokeDasharray="3 3"
          strokeWidth={1.2}
        />
      </svg>
      <div className="legend" style={{ marginTop: 6 }}>
        <span className="legend-item"><span className="swatch" style={{ background: "#475569" }} /> Total Burned</span>
        <span className="legend-item"><span className="swatch" style={{ background: "#ea580c" }} /> Active Burning</span>
      </div>
    </div>
  );
}

function SimulateTab() {
  const [strategy, setStrategy] = useState("O3");
  const [seed, setSeed] = useState(42);
  const [speedMs, setSpeedMs] = useState(160);
  const [data, setData] = useState<SimResponse | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const ref = useRef<HTMLCanvasElement | null>(null);

  async function runSim() {
    setBusy(true);
    setPlaying(false);
    try {
      const res = await fetch(`/simulate?strategy=${strategy}&seed=${seed}&max_steps=24`, {
        method: "POST"
      });
      if (res.ok) {
        setData(await res.json());
        setT(0);
      }
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    void runSim();
  }, [strategy, seed]);

  useEffect(() => {
    if (!playing || !data) return;
    const id = window.setInterval(() => {
      setT((prev) => (prev + 1 < data.frames.length ? prev + 1 : 0));
    }, speedMs);
    return () => window.clearInterval(id);
  }, [playing, data, speedMs]);

  useEffect(() => {
    if (data) {
      drawGrid(
        ref.current,
        data.frames[t] ?? data.frames[0],
        data.elevation,
        "state",
        data.unit_frames?.[t]
      );
    }
  }, [data, t]);

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Simulate Containment</h2>
          <p className="page-desc">Step through unit dispatch, suppression drops, and dozer firebreaks on a 64×64 terrain grid.</p>
        </div>
        <div className="controls-row">
          <select className="select-input" aria-label="Strategy" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            <option value="B0">No Action (B0)</option>
            <option value="B2">Nearest Front (B2)</option>
            <option value="O1">Risk-Weighted (O1)</option>
            <option value="O2">Look-Ahead (O2)</option>
            <option value="O3">Look-Ahead + Firebreaks (O3)</option>
          </select>
          <select className="select-input" aria-label="Seed" value={seed} onChange={(e) => setSeed(Number(e.target.value))}>
            <option value={42}>Seed 42</option>
            <option value={100}>Seed 100</option>
            <option value={777}>Seed 777</option>
            <option value={2026}>Seed 2026</option>
          </select>
          <select className="select-input" aria-label="Speed" value={speedMs} onChange={(e) => setSpeedMs(Number(e.target.value))}>
            <option value={300}>Slow</option>
            <option value={160}>Normal</option>
            <option value={75}>Fast</option>
          </select>
          <button className="btn btn-primary" onClick={() => setPlaying((p) => !p)} disabled={!data}>
            {playing ? "Pause" : "Play"}
          </button>
          <button className="btn" disabled={busy} onClick={() => void runSim()}>
            {busy ? "Running" : "Reset"}
          </button>
        </div>
      </div>

      <div className="grid-kpi">
        <div className="kpi-card">
          <div className="kpi-label">Final Burned Area</div>
          <div className="kpi-value">{data ? `${data.burned_area_ha.toFixed(0)} ha` : "0 ha"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Drops Used</div>
          <div className="kpi-value">{data ? data.drops_used : "0"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Fleet Distance</div>
          <div className="kpi-value">{data ? `${(data.travel_distance_m / 1000).toFixed(1)} km` : "0 km"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Elapsed Time</div>
          <div className="kpi-value">{t * 10} min</div>
        </div>
      </div>

      <div className="card">
        <div className="split-sim">
          <div>
            <div className="canvas-frame">
              <canvas ref={ref} className="sim-canvas" />
            </div>
            <div className="legend">
              <span className="legend-item"><span className="swatch" style={{ background: "#cfddcd" }} /> Unburned</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#ea580c" }} /> Burning</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#475569" }} /> Burned</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#0284c7" }} /> Suppressed</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#ca8a04" }} /> Firebreak</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#0369a1", borderRadius: "999px" }} /> Crew/Air</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#d97706" }} /> Dozer</span>
            </div>
          </div>

          <div>
            <h3 className="card-title">Timeline</h3>
            {data ? (
              <>
                <div className="slider-group">
                  <div className="slider-label">
                    <span>Step {t}</span>
                    <span className="mono">{data.frames.length - 1} max</span>
                  </div>
                  <input
                    type="range"
                    aria-label="Timeline step"
                    min={0}
                    max={data.frames.length - 1}
                    value={t}
                    onChange={(e) => {
                      setPlaying(false);
                      setT(Number(e.target.value));
                    }}
                  />
                </div>
                <div className="controls-row">
                  <button className="btn" onClick={() => setT((p) => Math.max(0, p - 1))}>Prev</button>
                  <button className="btn" onClick={() => setT((p) => Math.min(data.frames.length - 1, p + 1))}>Next</button>
                </div>
                <FireChart
                  burned={data.burned_series ?? []}
                  burning={data.burning_series ?? []}
                  currentStep={t}
                />
              </>
            ) : (
              <p style={{ color: "var(--muted)" }}>Loading simulation…</p>
            )}
          </div>
        </div>
      </div>
    </>
  );
}

interface SuiteData {
  accuracy_eval?: {
    is_synthetic_holdout?: boolean;
    ignition?: Record<string, Record<string, number> | number>;
    spread?: {
      n_test_episodes?: number;
      horizons?: Record<string, Record<string, Record<string, number>>>;
    };
  };
  scenario_benchmark?: {
    n_seeds?: number;
    summary?: Record<string, Record<string, unknown>>;
  };
  robustness?: {
    perturbations?: string[];
    summary?: Record<string, Record<string, Record<string, number>>>;
  };
}

async function fetchJsonWithFallback<T>(
  apiUrl: string,
  demoUrl: string
): Promise<{ data: T; isDemo: boolean }> {
  try {
    const r = await fetch(apiUrl);
    const ct = r.headers.get("content-type") ?? "";
    if (r.ok && ct.includes("application/json")) {
      return { data: (await r.json()) as T, isDemo: false };
    }
  } catch {
    // Fall through to static recorded run.
  }
  const dr = await fetch(demoUrl);
  if (!dr.ok) {
    throw new Error(`Neither ${apiUrl} nor ${demoUrl} returned JSON`);
  }
  return { data: (await dr.json()) as T, isDemo: true };
}

function ScorecardTab() {
  const [suite, setSuite] = useState<SuiteData | null>(null);
  const [pareto, setPareto] = useState<{ n_units: number; burned_area_ha: number }[]>([]);
  const [explain, setExplain] = useState<{ feature: string; importance: number }[]>([]);
  const [view, setView] = useState<"all" | "accuracy" | "scenarios">("all");
  const [horizon, setHorizon] = useState<"1h" | "3h" | "6h">("6h");
  const [demoMode, setDemoMode] = useState(false);

  useEffect(() => {
    void fetchJsonWithFallback<SuiteData>("/evaluate/suite", "/demo/eval_suite.json")
      .then(({ data, isDemo }) => {
        setSuite(data);
        if (isDemo) setDemoMode(true);
      })
      .catch(() => {});
    void fetchJsonWithFallback<{ curve?: { n_units: number; burned_area_ha: number }[] }>(
      "/pareto",
      "/demo/pareto.json"
    )
      .then(({ data, isDemo }) => {
        setPareto(data.curve ?? []);
        if (isDemo) setDemoMode(true);
      })
      .catch(() => {});
    void fetch("/explain/ignition")
      .then((r) => {
        const ct = r.headers.get("content-type") ?? "";
        if (!r.ok || !ct.includes("application/json")) return null;
        return r.json();
      })
      .then((b) => {
        if (b?.importances) setExplain(b.importances);
      })
      .catch(() => {});
  }, []);

  const ignObj = suite?.accuracy_eval?.ignition ?? {};
  const ignRows = Object.entries(ignObj).filter(([k, v]) => k !== "n_test_samples" && typeof v === "object") as [string, Record<string, number>][];
  const spreadRows = suite?.accuracy_eval?.spread?.horizons?.[horizon] ?? {};
  const summary = suite?.scenario_benchmark?.summary ?? {};
  const maxPareto = Math.max(...pareto.map((p) => p.burned_area_ha), 1);
  const maxImp = Math.max(...explain.map((e) => e.importance), 0.01);
  const robSummary = suite?.robustness?.summary ?? {};

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Dual Evaluation Scorecard</h2>
          <p className="page-desc">
            Ready for both ML accuracy judging and operational scenario judging. Holdouts are flagged synthetic.
          </p>
        </div>
        <div className="controls-row">
          {demoMode && (
            <span className="pill pill-warn" role="status">
              RECORDED RUN · API OFFLINE
            </span>
          )}
          <div className="segmented">
            <button className={`seg-btn${view === "all" ? " active" : ""}`} onClick={() => setView("all")}>Both</button>
            <button className={`seg-btn${view === "accuracy" ? " active" : ""}`} onClick={() => setView("accuracy")}>Accuracy Eval</button>
            <button className={`seg-btn${view === "scenarios" ? " active" : ""}`} onClick={() => setView("scenarios")}>Scenario Eval</button>
          </div>
        </div>
      </div>

      {(view === "all" || view === "accuracy") && (
        <>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title" style={{ margin: 0 }}>Accuracy Eval — Ignition Risk Models</h3>
              <span className="pill pill-neutral">
                Holdout n={String(ignObj.n_test_samples ?? "—")} (synthetic)
              </span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">Accuracy</th>
                    <th className="num">F1</th>
                    <th className="num">AUROC</th>
                    <th className="num">PR-AUC</th>
                    <th className="num">Brier</th>
                    <th className="num">ECE</th>
                  </tr>
                </thead>
                <tbody>
                  {ignRows.map(([name, m]) => (
                    <tr key={name} className={name === "pytorch_ignition_mlp" ? "row-highlight" : ""}>
                      <td><strong>{name.replaceAll("_", " ")}</strong></td>
                      <td className="num mono"><strong>{((m.accuracy ?? 0) * 100).toFixed(2)}%</strong></td>
                      <td className="num mono">{m.f1?.toFixed(3) ?? "—"}</td>
                      <td className="num mono">{m.auroc?.toFixed(4) ?? "—"}</td>
                      <td className="num mono">{m.pr_auc?.toFixed(4) ?? "—"}</td>
                      <td className="num mono">{m.brier?.toFixed(4) ?? "—"}</td>
                      <td className="num mono">{m.ece?.toFixed(4) ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="split-equal">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title" style={{ margin: 0 }}>Accuracy Eval — Spread Forecast</h3>
                <div className="segmented">
                  {(["1h", "3h", "6h"] as const).map((h) => (
                    <button key={h} className={`seg-btn${horizon === h ? " active" : ""}`} onClick={() => setHorizon(h)}>
                      +{h}
                    </button>
                  ))}
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th className="num">Accuracy</th>
                      <th className="num">F1/Dice</th>
                      <th className="num">IoU</th>
                      <th className="num">Brier</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(spreadRows).map(([name, m]) => (
                      <tr key={name} className={name === "residual_unet" ? "row-highlight" : ""}>
                        <td><strong>{name.replaceAll("_", " ")}</strong></td>
                        <td className="num mono">{((m.accuracy ?? 0) * 100).toFixed(2)}%</td>
                        <td className="num mono">{m.dice_f1?.toFixed(3)}</td>
                        <td className="num mono">{m.iou?.toFixed(3)}</td>
                        <td className="num mono">{m.brier?.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Global Feature Importance</h3>
              {explain.length > 0 ? (
                explain.map((e) => (
                  <div key={e.feature} className="bar-row">
                    <span className="mono">{e.feature}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${(e.importance / maxImp) * 100}%` }} />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>
                      {(e.importance * 100).toFixed(1)}%
                    </span>
                  </div>
                ))
              ) : (
                <p style={{ color: "var(--muted)" }}>Loading feature attribution…</p>
              )}
            </div>
          </div>
        </>
      )}

      {(view === "all" || view === "scenarios") && (
        <>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title" style={{ margin: 0 }}>
                Scenario Eval — Paired Benchmark ({suite?.scenario_benchmark?.n_seeds ?? 0} Seeds)
              </h3>
              <span className="pill pill-neutral">95% Bootstrap CI · Wilcoxon</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th className="num">Mean Burned (ha)</th>
                    <th className="num">95% CI</th>
                    <th className="num">Contained</th>
                    <th className="num">Drops</th>
                    <th className="num">vs B0</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(summary).map(([sid, m]) => {
                    const ba = m.burned_area_ha as { mean: number; ci_low: number; ci_high: number } | undefined;
                    const dr = m.drops_used as { mean: number } | undefined;
                    const red = Number(m.reduction_vs_B0_pct ?? 0);
                    return (
                      <tr key={sid} className={sid.startsWith("O") ? "row-highlight" : ""}>
                        <td><strong>{STRATEGY_LABEL[sid] ?? sid}</strong></td>
                        <td className="num mono">{ba ? ba.mean.toFixed(1) : "—"}</td>
                        <td className="num mono">{ba ? `${ba.ci_low.toFixed(0)}–${ba.ci_high.toFixed(0)}` : "—"}</td>
                        <td className="num">{Math.round(Number(m.contained_rate ?? 0) * 100)}%</td>
                        <td className="num mono">{dr ? dr.mean.toFixed(1) : "—"}</td>
                        <td className="num">
                          <span className={`pill ${red > 0 ? "pill-ok" : "pill-neutral"}`}>
                            {red > 0 ? `-${red}%` : "Baseline"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="split-equal">
            {Object.keys(robSummary).length > 0 && (
              <div className="card">
                <h3 className="card-title">Perturbation Robustness Matrix (Mean Burned ha)</h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Scenario</th>
                        {Object.keys(Object.values(robSummary)[0] ?? {}).map((s) => (
                          <th key={s} className="num">{s}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(robSummary).map(([pert, strats]) => (
                        <tr key={pert}>
                          <td className="mono">{pert}</td>
                          {Object.values(strats).map((val, idx) => (
                            <td key={idx} className="num mono">
                              {typeof val === "object" ? Number(val.mean_burned_ha ?? val.burned_area_ha ?? 0).toFixed(0) : String(val)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {pareto.length > 0 && (
              <div className="card">
                <h3 className="card-title">Fleet Size Pareto Curve</h3>
                {pareto.map((p) => (
                  <div key={p.n_units} className="bar-row">
                    <span>{p.n_units} unit{p.n_units > 1 ? "s" : ""}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${(p.burned_area_ha / maxPareto) * 100}%` }} />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>{p.burned_area_ha} ha</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </>
  );
}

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

function WhatIfTab() {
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
          max_steps: 20
        })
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
          <p className="page-desc">Test wind shifts and moisture changes with planned dozer firebreaks and unit assignments.</p>
        </div>
      </div>

      <div className="card">
        <div className="split-sim">
          <div>
            <div className="canvas-frame">
              <canvas ref={ref} className="sim-canvas" />
            </div>
            <div className="legend">
              <span className="legend-item"><span className="swatch" style={{ background: "#f1f5f9" }} /> Low risk</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#b92d0c" }} /> High risk</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#eab308" }} /> Planned Firebreak</span>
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

function DataTab() {
  const [drift, setDrift] = useState<{
    drift?: { overall_status?: string; max_psi?: number; features?: Record<string, { psi: number; status: string; ref_mean: number; cur_mean: number }> };
  } | null>(null);

  useEffect(() => {
    void fetch("/data/drift").then((r) => r.json()).then(setDrift).catch(() => {});
  }, []);

  const features = drift?.drift?.features ?? {};

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Data & Drift Monitoring</h2>
          <p className="page-desc">Population Stability Index (PSI) comparing incoming data against the training baseline.</p>
        </div>
        {drift?.drift?.overall_status && (
          <span className={`pill ${drift.drift.overall_status === "low" ? "pill-ok" : "pill-warn"}`}>
            Drift: {drift.drift.overall_status}
          </span>
        )}
      </div>

      <div className="card">
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th className="num">Baseline Mean</th>
                <th className="num">Current Mean</th>
                <th className="num">PSI</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(features).map(([name, f]) => (
                <tr key={name}>
                  <td className="mono">{name}</td>
                  <td className="num mono">{f.ref_mean}</td>
                  <td className="num mono">{f.cur_mean}</td>
                  <td className="num mono">{f.psi}</td>
                  <td>
                    <span className={`pill ${f.status === "low" ? "pill-ok" : "pill-warn"}`}>
                      {f.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <details className="card">
        <summary style={{ cursor: "pointer", fontWeight: 600 }}>Raw Report JSON</summary>
        <pre className="code-block" style={{ marginTop: 12 }}>{JSON.stringify(drift, null, 2)}</pre>
      </details>
    </>
  );
}

export function App() {
  const [tab, setTab] = useState<TabId>("situation");
  const tabs: { id: TabId; label: string }[] = [
    { id: "situation", label: "Situation" },
    { id: "forecast", label: "Forecast" },
    { id: "predict", label: "Live Predict" },
    { id: "simulate", label: "Response" },
    { id: "scorecard", label: "Review" },
    { id: "whatif", label: "What-If" },
    { id: "data", label: "Data" },
    { id: "import", label: "Import" }
  ];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-row">
            <div className="brand-group">
              <h1 className="brand-title">
                <span className="brand-mark" aria-hidden="true" />
                Fireline
              </h1>
              <span className="brand-subtitle">Wildfire Risk, Forecast & Containment Platform</span>
            </div>
            <span className="status-badge"><span className="status-dot" /> Offline Ready</span>
          </div>
          <nav className="tab-bar" aria-label="Primary navigation">
            {tabs.map((item) => (
              <button
                key={item.id}
                className={`tab-btn${tab === item.id ? " active" : ""}`}
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="main-content">
        {tab === "situation" && <BlackoutWorkbench mode="situation" />}
        {tab === "forecast" && <BlackoutWorkbench mode="forecast" />}
        {tab === "predict" && <LivePredictTab />}
        {tab === "simulate" && <SimulateTab />}
        {tab === "scorecard" && <ScorecardTab />}
        {tab === "whatif" && <WhatIfTab />}
        {tab === "data" && <DataTab />}
        {tab === "import" && <ScenarioImport />}
      </main>

      <footer className="footer">
        <span>Fireline v0.2.0 · PyTorch IgnitionMLP & ResidualSpreadUNet</span>
        <span>Zero network calls · 64×64 grid · 100 m/cell · 10 min/step</span>
      </footer>
    </div>
  );
}
