import { useEffect, useRef, useState } from "react";
import { ScenarioImport } from "./pages/ScenarioImport";

type TabId = "simulate" | "compare" | "models" | "data" | "whatif" | "import";

const STRATEGY_LABEL: Record<string, string> = {
  B0: "No Action",
  B2: "Nearest Front",
  O1: "Risk-Weighted",
  O2: "Look-Ahead",
  O3: "Look-Ahead + Firebreaks"
};

function drawGrid(
  canvas: HTMLCanvasElement | null,
  grid: number[][],
  elev?: number[][],
  mode: "state" | "prob" = "state"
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
        const red = Math.round(241 + (180 - 241) * p);
        const green = Math.round(245 + (60 - 245) * p);
        const blue = Math.round(249 + (15 - 249) * p);
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
      } else {
        const st = grid[r][c];
        const shade = elev
          ? Math.max(0, Math.min(28, Math.round(((elev[r][c] - 1600) / 700) * 28)))
          : 0;
        if (st === 1) ctx.fillStyle = "#ea580c";
        else if (st === 2) ctx.fillStyle = "#475569";
        else if (st === 3) ctx.fillStyle = "#0284c7";
        else if (st === 4) ctx.fillStyle = "#ca8a04";
        else ctx.fillStyle = `rgb(${214 - shade},${228 - shade},${212 - shade})`;
      }
      ctx.fillRect(c * s, r * s, s, s);
    }
  }
}

interface SimResponse {
  elevation: number[][];
  frames: number[][][];
  burned_area_ha: number;
  drops_used: number;
  travel_distance_m: number;
  config_hash: string;
}

function SimulateTab() {
  const [strategy, setStrategy] = useState("O1");
  const [data, setData] = useState<SimResponse | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const ref = useRef<HTMLCanvasElement | null>(null);

  async function runSim() {
    setBusy(true);
    setPlaying(false);
    try {
      const res = await fetch(`/simulate?strategy=${strategy}&seed=42&max_steps=24`, {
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
  }, [strategy]);

  useEffect(() => {
    if (!playing || !data) return;
    const id = window.setInterval(() => {
      setT((prev) => (prev + 1 < data.frames.length ? prev + 1 : 0));
    }, 180);
    return () => window.clearInterval(id);
  }, [playing, data]);

  useEffect(() => {
    if (data) drawGrid(ref.current, data.frames[t] ?? data.frames[0], data.elevation, "state");
  }, [data, t]);

  return (
    <>
      <div className="page-header">
        <h2 className="page-title">Simulate</h2>
        <div className="controls-row">
          <select
            className="select-input"
            aria-label="Strategy"
            value={strategy}
            onChange={(e) => setStrategy(e.target.value)}
          >
            <option value="B0">No Action</option>
            <option value="B2">Nearest Front</option>
            <option value="O1">Risk-Weighted</option>
            <option value="O2">Look-Ahead</option>
            <option value="O3">Look-Ahead + Firebreaks</option>
          </select>
          <button
            className="btn btn-primary"
            onClick={() => setPlaying((p) => !p)}
            disabled={!data}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button className="btn" disabled={busy} onClick={() => void runSim()}>
            {busy ? "Running" : "Reset"}
          </button>
        </div>
      </div>

      <div className="grid-kpi">
        <div className="kpi-card">
          <div className="kpi-label">Burned Area</div>
          <div className="kpi-value">{data ? `${data.burned_area_ha.toFixed(0)} ha` : "0 ha"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Drops Used</div>
          <div className="kpi-value">{data ? data.drops_used : "0"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Distance</div>
          <div className="kpi-value">{data ? `${(data.travel_distance_m / 1000).toFixed(1)} km` : "0 km"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Time</div>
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
            </div>
          </div>

          <div>
            <h3 className="card-title">Timeline</h3>
            {data ? (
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
            ) : (
              <p style={{ color: "var(--muted)" }}>Loading simulation</p>
            )}
          </div>
        </div>
      </div>
    </>
  );
}

function CompareTab() {
  const [data, setData] = useState<{
    n_seeds?: number;
    summary?: Record<string, Record<string, unknown>>;
  } | null>(null);
  const [pareto, setPareto] = useState<{ n_units: number; burned_area_ha: number }[]>([]);

  useEffect(() => {
    void fetch("/compare").then((r) => r.json()).then(setData).catch(() => {});
    void fetch("/pareto").then((r) => r.json()).then((b) => setPareto(b.curve ?? [])).catch(() => {});
  }, []);

  const summary = data?.summary ?? {};
  const maxPareto = Math.max(...pareto.map((p) => p.burned_area_ha), 1);

  return (
    <>
      <div className="page-header">
        <h2 className="page-title">Compare</h2>
      </div>

      <div className="card">
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="num">Burned (ha)</th>
                <th className="num">Contained</th>
                <th className="num">Drops</th>
                <th className="num">Reduction</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(summary).map(([sid, m]) => {
                const ba = m.burned_area_ha as { mean: number } | undefined;
                const dr = m.drops_used as { mean: number } | undefined;
                const red = Number(m.reduction_vs_B0_pct ?? 0);
                return (
                  <tr key={sid}>
                    <td><strong>{STRATEGY_LABEL[sid] ?? sid}</strong></td>
                    <td className="num mono">{ba ? ba.mean.toFixed(1) : String(m.mean_burned_ha ?? "")}</td>
                    <td className="num">{Math.round(Number(m.contained_rate ?? 0) * 100)}%</td>
                    <td className="num mono">{dr ? dr.mean.toFixed(1) : String(m.mean_drops ?? "")}</td>
                    <td className="num">
                      <span className={`pill ${red > 0 ? "pill-ok" : "pill-neutral"}`}>
                        {red > 0 ? `${red}%` : "Baseline"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {pareto.length > 0 && (
        <div className="card">
          <h3 className="card-title">Fleet Size</h3>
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
    </>
  );
}

function ModelsTab() {
  const [models, setModels] = useState<{
    ignition?: Record<string, Record<string, number>>;
    spread?: { horizons?: Record<string, Record<string, Record<string, number>>> };
  } | null>(null);
  const [explain, setExplain] = useState<{ feature: string; importance: number }[]>([]);

  useEffect(() => {
    void fetch("/models").then((r) => r.json()).then(setModels).catch(() => {});
    void fetch("/explain/ignition")
      .then((r) => r.json())
      .then((b) => setExplain(b.importances ?? []))
      .catch(() => {});
  }, []);

  const maxImp = Math.max(...explain.map((e) => e.importance), 0.01);
  const spread6h = models?.spread?.horizons?.["6h"];

  return (
    <>
      <div className="page-header">
        <h2 className="page-title">Models</h2>
      </div>

      <div className="split-equal">
        <div className="card">
          <h3 className="card-title">Spread Forecast (6h)</h3>
          {spread6h ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">IoU</th>
                    <th className="num">F1</th>
                    <th className="num">Brier</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(spread6h).map(([name, m]) => (
                    <tr key={name}>
                      <td><strong>{name.replaceAll("_", " ")}</strong></td>
                      <td className="num mono">{m.iou?.toFixed(3)}</td>
                      <td className="num mono">{m.dice_f1?.toFixed(3)}</td>
                      <td className="num mono">{m.brier?.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p style={{ color: "var(--muted)" }}>Loading metrics</p>
          )}
        </div>

        <div className="card">
          <h3 className="card-title">Feature Importance</h3>
          {explain.length > 0 ? (
            explain.map((e) => (
              <div key={e.feature} className="bar-row">
                <span className="mono">{e.feature}</span>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${(e.importance / maxImp) * 100}%` }} />
                </div>
                <span className="mono" style={{ textAlign: "right" }}>
                  {(e.importance * 100).toFixed(0)}%
                </span>
              </div>
            ))
          ) : (
            <p style={{ color: "var(--muted)" }}>Loading</p>
          )}
        </div>
      </div>

      <details className="card">
        <summary style={{ cursor: "pointer", fontWeight: 600 }}>Raw Metrics JSON</summary>
        <pre className="code-block" style={{ marginTop: 12 }}>{JSON.stringify(models, null, 2)}</pre>
      </details>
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
        <h2 className="page-title">Data</h2>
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

function WhatIfTab() {
  const [wind, setWind] = useState(6.0);
  const [moist, setMoist] = useState(0.12);
  const [res, setRes] = useState<{
    burned_area_ci: { mean: number; ci_low: number; ci_high: number };
    config_hash: string;
    prob_grid_downsampled: number[][];
    replan_marker_step: number;
  } | null>(null);
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const id = window.setTimeout(() => {
      void fetch("/whatif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          wind_speed_mps: wind,
          fuel_moisture: moist,
          n_ensemble: 5,
          max_steps: 20
        })
      })
        .then((r) => r.json())
        .then(setRes)
        .catch(() => {});
    }, 180);
    return () => window.clearTimeout(id);
  }, [wind, moist]);

  useEffect(() => {
    if (res) drawGrid(ref.current, res.prob_grid_downsampled, undefined, "prob");
  }, [res]);

  return (
    <>
      <div className="page-header">
        <h2 className="page-title">What-If</h2>
      </div>

      <div className="card">
        <div className="split-sim">
          <div>
            <div className="canvas-frame">
              <canvas ref={ref} className="sim-canvas" />
            </div>
            <div className="legend">
              <span className="legend-item"><span className="swatch" style={{ background: "#f1f5f9" }} /> Low risk</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#b43c0f" }} /> High risk</span>
            </div>
          </div>

          <div>
            <div className="slider-group">
              <div className="slider-label">
                <span>Wind Speed</span>
                <span className="mono">{wind.toFixed(1)} m/s</span>
              </div>
              <input
                type="range"
                min={0}
                max={14}
                step={0.5}
                value={wind}
                onChange={(e) => setWind(Number(e.target.value))}
              />
            </div>
            <div className="slider-group">
              <div className="slider-label">
                <span>Fuel Moisture</span>
                <span className="mono">{moist.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.04}
                max={0.35}
                step={0.01}
                value={moist}
                onChange={(e) => setMoist(Number(e.target.value))}
              />
            </div>

            {res && (
              <div className="grid-kpi" style={{ marginTop: 16 }}>
                <div className="kpi-card">
                  <div className="kpi-label">Expected Burned</div>
                  <div className="kpi-value">{res.burned_area_ci.mean.toFixed(0)} ha</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Range</div>
                  <div className="kpi-value" style={{ fontSize: 16, paddingTop: 4 }}>
                    {res.burned_area_ci.ci_low.toFixed(0)} to {res.burned_area_ci.ci_high.toFixed(0)} ha
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}

export function App() {
  const [tab, setTab] = useState<TabId>("simulate");
  const tabs: { id: TabId; label: string }[] = [
    { id: "simulate", label: "Simulate" },
    { id: "compare", label: "Compare" },
    { id: "models", label: "Models" },
    { id: "data", label: "Data" },
    { id: "whatif", label: "What-If" },
    { id: "import", label: "Import" }
  ];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-row">
            <h1 className="brand-title">
              <span className="brand-mark" aria-hidden="true" />
              Fireline
            </h1>
            <span className="status-badge">Offline</span>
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
        {tab === "simulate" && <SimulateTab />}
        {tab === "compare" && <CompareTab />}
        {tab === "models" && <ModelsTab />}
        {tab === "data" && <DataTab />}
        {tab === "whatif" && <WhatIfTab />}
        {tab === "import" && <ScenarioImport />}
      </main>
    </div>
  );
}
