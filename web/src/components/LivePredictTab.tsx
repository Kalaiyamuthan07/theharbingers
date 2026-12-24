import { useEffect, useRef, useState } from "react";
import { drawGrid, gaugeColor, tierPillClass } from "./gridCanvas";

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

export function LivePredictTab() {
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
          pop,
        }),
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
          mc_samples: 6,
        }),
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
            Try the two PyTorch models live. Both were trained on synthetic data and are separate from the
            Blackout forecast on the Situation tab.
          </p>
        </div>
        <span className="meta-chip">PyTorch Live · Calibrated · MC-Dropout</span>
      </div>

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
                      backgroundColor: gaugeColor(ignPred.probability),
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
