import { useEffect, useRef, useState } from "react";
import { ScenarioImport } from "./pages/ScenarioImport";

type TabId = "command" | "compare" | "quality" | "models" | "whatif" | "import";

const CARD: React.CSSProperties = {
  background: "#1e293b",
  border: "1px solid #334155",
  borderRadius: 10,
  padding: 16,
  marginBottom: 16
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
  const s = 9;
  canvas.width = w * s;
  canvas.height = h * s;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (mode === "prob") {
        const p = Math.max(0, Math.min(1, grid[r][c]));
        ctx.fillStyle = `rgb(${Math.round(25 + 230 * p)},${Math.round(40 + 115 * p * (1 - p))},${Math.round(60 * (1 - p))})`;
      } else {
        const st = grid[r][c];
        const shade = elev ? Math.max(0, Math.min(40, Math.round(((elev[r][c] - 1600) / 700) * 40))) : 0;
        if (st === 1) ctx.fillStyle = "#f97316";
        else if (st === 2) ctx.fillStyle = "#334155";
        else if (st === 3) ctx.fillStyle = "#38bdf8";
        else if (st === 4) ctx.fillStyle = "#eab308";
        else ctx.fillStyle = `rgb(${22 + shade},${52 + shade},${38 + shade})`;
      }
      ctx.fillRect(c * s, r * s, s, s);
    }
  }
}

function CommandCenterTab() {
  const [strategy, setStrategy] = useState("O1");
  const [data, setData] = useState<{ elevation: number[][]; frames: number[][][]; burned_area_ha: number; drops_used: number; travel_distance_m: number; config_hash: string } | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const ref = useRef<HTMLCanvasElement | null>(null);

  async function runSim() {
    setBusy(true);
    setPlaying(false);
    const res = await fetch(`/simulate?strategy=${strategy}&seed=42&max_steps=24`, { method: "POST" });
    if (res.ok) {
      const body = await res.json();
      setData(body);
      setT(0);
    }
    setBusy(false);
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
    <div style={CARD}>
      <div style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 12 }}>
        <h2 style={{ margin: 0, marginRight: "auto" }}>Command Center</h2>
        <select value={strategy} onChange={(e) => setStrategy(e.target.value)} style={{ background: "#0f172a", color: "#e2e8f0", padding: 6, borderRadius: 6 }}>
          <option value="B0">B0 (No Action)</option>
          <option value="B2">B2 (Nearest Front)</option>
          <option value="O1">O1 (Hungarian)</option>
          <option value="O2">O2 (Look-Ahead)</option>
          <option value="O3">O3 (+Firebreaks)</option>
        </select>
        <button onClick={() => setPlaying((p) => !p)} style={{ background: "#ea580c", color: "#fff", border: "none", borderRadius: 6, padding: "6px 12px", cursor: "pointer" }}>
          {playing ? "Pause" : "Play"}
        </button>
        <button disabled={busy} onClick={() => void runSim()} style={{ background: "#334155", color: "#fff", border: "none", borderRadius: 6, padding: "6px 12px", cursor: "pointer" }}>
          Re-run
        </button>
      </div>
      <div style={{ display: "flex", gap: 20, flexWrap: "wrap" }}>
        <canvas ref={ref} style={{ borderRadius: 8, border: "1px solid #475569", imageRendering: "pixelated" }} />
        <div>
          {data && (
            <>
              <p>Step: <b>{t} / {data.frames.length - 1}</b> ({t * 10} min)</p>
              <input type="range" min={0} max={data.frames.length - 1} value={t} onChange={(e) => setT(Number(e.target.value))} style={{ width: 220 }} />
              <p>Final Burned Area: <b>{data.burned_area_ha} ha</b></p>
              <p>Drops Used: <b>{data.drops_used}</b></p>
              <p>Unit Travel: <b>{data.travel_distance_m} m</b></p>
              <p style={{ color: "#94a3b8", fontSize: 12 }}>Config hash: <code>{data.config_hash}</code></p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function CompareTab() {
  const [data, setData] = useState<{ n_seeds?: number; summary?: Record<string, Record<string, unknown>> } | null>(null);
  const [pareto, setPareto] = useState<{ n_units: number; burned_area_ha: number }[]>([]);
  useEffect(() => {
    void fetch("/compare").then((r) => r.json()).then(setData).catch(() => {});
    void fetch("/pareto").then((r) => r.json()).then((b) => setPareto(b.curve ?? [])).catch(() => {});
  }, []);
  const summary = data?.summary ?? {};
  return (
    <div style={CARD}>
      <h2 style={{ marginTop: 0 }}>Compare — Paired Benchmark ({data?.n_seeds ?? "?"} seeds)</h2>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
        <thead>
          <tr style={{ textAlign: "left", borderBottom: "1px solid #475569" }}>
            <th style={{ padding: 6 }}>Strategy</th>
            <th style={{ padding: 6 }}>Burned Area (ha, 95% CI)</th>
            <th style={{ padding: 6 }}>Contained</th>
            <th style={{ padding: 6 }}>Drops</th>
            <th style={{ padding: 6 }}>vs B0</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(summary).map(([sid, m]) => {
            const ba = m.burned_area_ha as { mean: number; ci_low: number; ci_high: number } | undefined;
            const dr = m.drops_used as { mean: number } | undefined;
            return (
              <tr key={sid} style={{ borderBottom: "1px solid #334155" }}>
                <td style={{ padding: 6 }}><b>{sid}</b></td>
                <td style={{ padding: 6 }}>{ba ? `${ba.mean} [${ba.ci_low}, ${ba.ci_high}]` : String(m.mean_burned_ha ?? "")}</td>
                <td style={{ padding: 6 }}>{Math.round(Number(m.contained_rate ?? 0) * 100)}%</td>
                <td style={{ padding: 6 }}>{dr ? dr.mean : String(m.mean_drops ?? "")}</td>
                <td style={{ padding: 6, color: "#4ade80" }}>{String(m.reduction_vs_B0_pct ?? 0)}%</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {pareto.length > 0 && (
        <div style={{ marginTop: 16 }}>
          <h3>Pareto View (Burned Area vs. Unit Count)</h3>
          <p style={{ color: "#cbd5e1", fontSize: 14 }}>
            {pareto.map((p) => `${p.n_units}u: ${p.burned_area_ha} ha`).join("  ·  ")}
          </p>
        </div>
      )}
    </div>
  );
}

function ModelLabTab() {
  const [models, setModels] = useState<Record<string, unknown> | null>(null);
  const [explain, setExplain] = useState<{ feature: string; importance: number }[]>([]);
  useEffect(() => {
    void fetch("/models").then((r) => r.json()).then(setModels).catch(() => {});
    void fetch("/explain/ignition").then((r) => r.json()).then((b) => setExplain(b.importances ?? [])).catch(() => {});
  }, []);
  return (
    <div style={CARD}>
      <h2 style={{ marginTop: 0 }}>Model Lab (PyTorch Only · Synthetic Holdout)</h2>
      <pre style={{ background: "#0f172a", padding: 12, borderRadius: 8, overflow: "auto", maxHeight: 280, fontSize: 12 }}>
        {JSON.stringify(models, null, 2)}
      </pre>
      {explain.length > 0 && (
        <>
          <h3>IgnitionMLP Feature Importance</h3>
          <p style={{ color: "#cbd5e1", fontSize: 14 }}>
            {explain.map((e) => `${e.feature}: ${(e.importance * 100).toFixed(1)}%`).join("  ·  ")}
          </p>
        </>
      )}
    </div>
  );
}

function DataQualityTab() {
  const [drift, setDrift] = useState<Record<string, unknown> | null>(null);
  useEffect(() => {
    void fetch("/data/drift").then((r) => r.json()).then(setDrift).catch(() => {});
  }, []);
  return (
    <div style={CARD}>
      <h2 style={{ marginTop: 0 }}>Data Quality &amp; PSI Drift</h2>
      <pre style={{ background: "#0f172a", padding: 12, borderRadius: 8, overflow: "auto", maxHeight: 360, fontSize: 12 }}>
        {JSON.stringify(drift, null, 2)}
      </pre>
    </div>
  );
}

function WhatIfTab() {
  const [wind, setWind] = useState(6.0);
  const [moist, setMoist] = useState(0.12);
  const [res, setRes] = useState<{ burned_area_ci: { mean: number; ci_low: number; ci_high: number }; config_hash: string; prob_grid_downsampled: number[][]; replan_marker_step: number } | null>(null);
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const id = window.setTimeout(() => {
      void fetch("/whatif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ wind_speed_mps: wind, fuel_moisture: moist, n_ensemble: 5, max_steps: 20 })
      }).then((r) => r.json()).then(setRes).catch(() => {});
    }, 200);
    return () => window.clearTimeout(id);
  }, [wind, moist]);

  useEffect(() => {
    if (res) drawGrid(ref.current, res.prob_grid_downsampled, undefined, "prob");
  }, [res]);

  return (
    <div style={CARD}>
      <h2 style={{ marginTop: 0 }}>What-If Uncertainty Fan</h2>
      <div style={{ display: "flex", gap: 24, marginBottom: 12 }}>
        <label>Wind Speed: <b>{wind} m/s</b><br /><input type="range" min={0} max={14} step={0.5} value={wind} onChange={(e) => setWind(Number(e.target.value))} /></label>
        <label>Fuel Moisture: <b>{moist.toFixed(2)}</b><br /><input type="range" min={0.04} max={0.35} step={0.01} value={moist} onChange={(e) => setMoist(Number(e.target.value))} /></label>
      </div>
      {res && (
        <div style={{ display: "flex", gap: 20, alignItems: "center" }}>
          <canvas ref={ref} style={{ borderRadius: 8, border: "1px solid #475569", imageRendering: "pixelated" }} />
          <div>
            <p>Expected Burned: <b>{res.burned_area_ci.mean} ha</b></p>
            <p>95% CI: [{res.burned_area_ci.ci_low}, {res.burned_area_ci.ci_high}] ha</p>
            <p>Wind-shift replan marker: Step <b>{res.replan_marker_step}</b></p>
            <p style={{ color: "#94a3b8", fontSize: 12 }}>Replay hash: <code>{res.config_hash}</code></p>
          </div>
        </div>
      )}
    </div>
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
    <div style={{ maxWidth: 1120, margin: "0 auto", padding: 20 }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
        <h1 style={{ margin: 0, color: "#fb923c" }}>Fireline</h1>
        <span style={{ background: "#065f46", color: "#d1fae5", padding: "5px 10px", borderRadius: 6, fontSize: 12, fontWeight: 700 }}>
          OFFLINE OK
        </span>
      </header>
      <nav style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 16 }}>
        {tabs.map((item) => (
          <button
            key={item.id}
            onClick={() => setTab(item.id)}
            style={{
              background: tab === item.id ? "#ea580c" : "#1e293b",
              color: "#f8fafc",
              border: "1px solid #334155",
              borderRadius: 6,
              padding: "7px 14px",
              cursor: "pointer",
              fontWeight: 600
            }}
          >
            {item.label}
          </button>
        ))}
      </nav>
      {tab === "command" && <CommandCenterTab />}
      {tab === "compare" && <CompareTab />}
      {tab === "models" && <ModelLabTab />}
      {tab === "quality" && <DataQualityTab />}
      {tab === "whatif" && <WhatIfTab />}
      {tab === "import" && <ScenarioImport />}
    </div>
  );
}
