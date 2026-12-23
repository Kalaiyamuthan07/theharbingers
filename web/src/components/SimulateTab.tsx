import { useEffect, useRef, useState } from "react";
import { drawGrid, UnitPos } from "./gridCanvas";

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
  currentStep,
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

export function SimulateTab() {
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
        method: "POST",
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
          <p className="page-desc">
            Step through unit dispatch, suppression drops, and dozer firebreaks on a 64×64 terrain grid.
          </p>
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
