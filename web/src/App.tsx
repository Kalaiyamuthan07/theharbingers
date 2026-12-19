import { useEffect, useRef, useState } from "react";
import { ScenarioImport } from "./pages/ScenarioImport";

type TabId = "command" | "compare" | "models" | "quality" | "whatif" | "import";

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
        // High-contrast color-blind-safe sequential ramp on crisp white base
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
        if (st === 1) ctx.fillStyle = "#ea580c"; // burning
        else if (st === 2) ctx.fillStyle = "#475569"; // burned
        else if (st === 3) ctx.fillStyle = "#0284c7"; // suppressed
        else if (st === 4) ctx.fillStyle = "#ca8a04"; // firebreak
        else ctx.fillStyle = `rgb(${214 - shade},${228 - shade},${212 - shade})`; // hillshade terrain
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

function CommandCenterTab() {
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
        <div>
          <h2 className="page-title">Command Center</h2>
          <p className="page-desc">
            64 × 64 grid · 100 m cells (1.0 ha) · 10-minute step · Hillshade terrain from local DEM
          </p>
        </div>
        <div className="controls-row">
          <select
            className="select-input"
            aria-label="Dispatch strategy"
            value={strategy}
            onChange={(e) => setStrategy(e.target.value)}
          >
            <option value="B0">B0 — No Action</option>
            <option value="B2">B2 — Nearest Front Greedy</option>
            <option value="O1">O1 — Risk-Weighted Hungarian</option>
            <option value="O2">O2 — Surrogate Look-Ahead</option>
            <option value="O3">O3 — Look-Ahead + Firebreaks</option>
          </select>
          <button
            className="btn btn-primary"
            onClick={() => setPlaying((p) => !p)}
            disabled={!data}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button className="btn" disabled={busy} onClick={() => void runSim()}>
            {busy ? "Running…" : "Re-run"}
          </button>
        </div>
      </div>

      <div className="grid-kpi">
        <div className="kpi-card">
          <div className="kpi-label">Final Burned Area</div>
          <div className="kpi-value">{data ? `${data.burned_area_ha.toFixed(0)} ha` : "—"}</div>
          <div className="kpi-sub">Strategy: {strategy}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Drops Used</div>
          <div className="kpi-value">{data ? data.drops_used : "—"}</div>
          <div className="kpi-sub">Capacity &amp; cooldown enforced</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Unit Travel</div>
          <div className="kpi-value">{data ? `${(data.travel_distance_m / 1000).toFixed(2)} km` : "—"}</div>
          <div className="kpi-sub">Cumulative fleet distance</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Replay Hash</div>
          <div className="kpi-value mono" style={{ fontSize: 16, paddingTop: 6 }}>
            {data ? data.config_hash : "—"}
          </div>
          <div className="kpi-sub">Deterministic seed 42</div>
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
            <h3 className="card-title">Simulation Timeline</h3>
            {data ? (
              <>
                <div className="slider-group">
                  <div className="slider-label">
                    <span>Step {t} of {data.frames.length - 1}</span>
                    <span className="mono">{t * 10} min</span>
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
                <p style={{ color: "var(--muted)", fontSize: 13, marginTop: 12 }}>
                  Fire propagation is driven by terrain slope, fuel density, fuel moisture,
                  and meteorological wind direction (blowing FROM degrees).
                </p>
              </>
            ) : (
              <p style={{ color: "var(--muted)" }}>Loading simulation frames…</p>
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
        <div>
          <h2 className="page-title">Compare Strategies</h2>
          <p className="page-desc">
            Paired multi-seed benchmark ({data?.n_seeds ?? "—"} seeds) with 95% bootstrap confidence intervals
          </p>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Paired Benchmark Summary</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th className="num">Burned Area (ha, 95% CI)</th>
                <th className="num">Contained Rate</th>
                <th className="num">Mean Drops</th>
                <th className="num">Reduction vs B0</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(summary).map(([sid, m]) => {
                const ba = m.burned_area_ha as
                  | { mean: number; ci_low: number; ci_high: number }
                  | undefined;
                const dr = m.drops_used as { mean: number } | undefined;
                const red = Number(m.reduction_vs_B0_pct ?? 0);
                return (
                  <tr key={sid}>
                    <td><strong>{sid}</strong></td>
                    <td className="num mono">
                      {ba
                        ? `${ba.mean.toFixed(2)} [${ba.ci_low.toFixed(1)}, ${ba.ci_high.toFixed(1)}]`
                        : String(m.mean_burned_ha ?? "—")}
                    </td>
                    <td className="num">{Math.round(Number(m.contained_rate ?? 0) * 100)}%</td>
                    <td className="num">{dr ? dr.mean.toFixed(2) : String(m.mean_drops ?? "—")}</td>
                    <td className="num">
                      <span className={`pill ${red > 0 ? "pill-ok" : "pill-neutral"}`}>
                        {red > 0 ? `-${red}%` : "0%"}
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
          <h3 className="card-title">Pareto View — Burned Area vs. Unit Count</h3>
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

function ModelLabTab() {
  const [models, setModels] = useState<Record<string, unknown> | null>(null);
  const [explain, setExplain] = useState<{ feature: string; importance: number }[]>([]);

  useEffect(() => {
    void fetch("/models").then((r) => r.json()).then(setModels).catch(() => {});
    void fetch("/explain/ignition")
      .then((r) => r.json())
      .then((b) => setExplain(b.importances ?? []))
      .catch(() => {});
  }, []);

  const maxImp = Math.max(...explain.map((e) => e.importance), 0.01);

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Model Lab</h2>
          <p className="page-desc">
            PyTorch models tracked offline in MLflow · Holdout metrics flagged as synthetic
          </p>
        </div>
        <span className="pill pill-warn">Synthetic Holdout</span>
      </div>

      <div className="split-equal">
        <div className="card">
          <h3 className="card-title">IgnitionMLP Feature Importance</h3>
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
            <p style={{ color: "var(--muted)" }}>No feature importance available yet.</p>
          )}
        </div>

        <div className="card">
          <h3 className="card-title">Full Evaluation Metrics</h3>
          <pre className="code-block">{JSON.stringify(models, null, 2)}</pre>
        </div>
      </div>
    </>
  );
}

function DataQualityTab() {
  const [drift, setDrift] = useState<Record<string, unknown> | null>(null);
  useEffect(() => {
    void fetch("/data/drift").then((r) => r.json()).then(setDrift).catch(() => {});
  }, []);

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Data Quality &amp; Drift</h2>
          <p className="page-desc">
            Population Stability Index (PSI) drift check and latest cleaning audit summary
          </p>
        </div>
      </div>
      <div className="card">
        <h3 className="card-title">Latest Drift &amp; Quality Report</h3>
        <pre className="code-block">{JSON.stringify(drift, null, 2)}</pre>
      </div>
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
        <div>
          <h2 className="page-title">What-If Analysis</h2>
          <p className="page-desc">
            Sub-second ensemble burn-probability fan with adaptive wind-shift replanning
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
              <span className="legend-item"><span className="swatch" style={{ background: "#f1f5f9" }} /> P = 0.0</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#d29678" }} /> P = 0.5</span>
              <span className="legend-item"><span className="swatch" style={{ background: "#b43c0f" }} /> P = 1.0</span>
            </div>
          </div>

          <div>
            <h3 className="card-title">Environmental Parameters</h3>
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
                  <div className="kpi-value">{res.burned_area_ci.mean.toFixed(1)} ha</div>
                  <div className="kpi-sub">
                    95% CI [{res.burned_area_ci.ci_low.toFixed(1)}, {res.burned_area_ci.ci_high.toFixed(1)}]
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Replan Marker</div>
                  <div className="kpi-value">Step {res.replan_marker_step}</div>
                  <div className="kpi-sub mono">{res.config_hash}</div>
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
  const [tab, setTab] = useState<TabId>("command");
  const tabs: { id: TabId; label: string }[] = [
    { id: "command", label: "Command Center" },
    { id: "compare", label: "Compare" },
    { id: "models", label: "Model Lab" },
    { id: "quality", label: "Data Quality" },
    { id: "whatif", label: "What-If" },
    { id: "import", label: "Scenario Import" }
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
              <span className="brand-subtitle">
                Wildfire Simulation &amp; Containment Intelligence
              </span>
            </div>
            <span className="status-badge">
              <span className="status-dot" aria-hidden="true" />
              Offline OK
            </span>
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
        {tab === "command" && <CommandCenterTab />}
        {tab === "compare" && <CompareTab />}
        {tab === "models" && <ModelLabTab />}
        {tab === "quality" && <DataQualityTab />}
        {tab === "whatif" && <WhatIfTab />}
        {tab === "import" && <ScenarioImport />}
      </main>

      <footer className="footer">
        <span>Fireline v0.2 · 64 × 64 grid · 100 m / cell · 10-minute step</span>
        <span>PyTorch · Zero external CDN / map tile requests</span>
      </footer>
    </div>
  );
}
