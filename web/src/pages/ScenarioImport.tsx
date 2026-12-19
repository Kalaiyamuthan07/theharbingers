import { useEffect, useRef, useState } from "react";

interface MappingRow {
  raw_column: string;
  canonical_name: string | null;
  confidence: number;
  detected_unit: string;
  needs_confirmation: boolean;
}

interface DraftScenario {
  scenario_id: string;
  source_file: string;
  mappings: MappingRow[];
}

interface ScenarioKpi {
  mean_burned_ha: number;
  contained_rate: number;
  mean_drops: number;
  reduction_vs_B0_pct: number;
}

interface AnalyseResult {
  scenario_id: string;
  drift: { overall_status: string };
  prediction: {
    expected_burned_ha_6h: number;
  };
  strategy_kpis: Record<string, ScenarioKpi>;
  prob_grid_downsampled: number[][];
}

interface ScenarioEntry {
  scenario_id: string;
  name: string;
}

const LABELS: Record<string, string> = {
  B0: "No Action",
  B2: "Nearest Front",
  O3: "Look-Ahead + Firebreaks"
};

export function ScenarioImport() {
  const [scenarios, setScenarios] = useState<ScenarioEntry[]>([]);
  const [draft, setDraft] = useState<DraftScenario | null>(null);
  const [result, setResult] = useState<AnalyseResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  async function refreshScenarios() {
    try {
      const r = await fetch("/scenarios");
      if (r.ok) {
        const body = await r.json();
        setScenarios(body.scenarios ?? []);
      }
    } catch {
      /* backend offline */
    }
  }

  useEffect(() => {
    void refreshScenarios();
  }, []);

  useEffect(() => {
    if (!result || !canvasRef.current) return;
    const grid = result.prob_grid_downsampled;
    const h = grid.length;
    const w = grid[0]?.length ?? 0;
    if (!h || !w) return;
    const ctx = canvasRef.current.getContext("2d");
    if (!ctx) return;
    const scale = 9;
    canvasRef.current.width = w * scale;
    canvasRef.current.height = h * scale;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const p = Math.max(0, Math.min(1, grid[r][c]));
        ctx.fillStyle = `rgb(${Math.round(241 + (180 - 241) * p)},${Math.round(245 + (60 - 245) * p)},${Math.round(249 + (15 - 249) * p)})`;
        ctx.fillRect(c * scale, r * scale, scale, scale);
      }
    }
  }, [result]);

  async function handleUpload(file: File | undefined) {
    if (!file) return;
    setError(null);
    setResult(null);
    setBusy(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/scenarios/import", { method: "POST", body: form });
      if (!res.ok) throw new Error(await res.text());
      setDraft(await res.json());
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleAnalyse() {
    if (!draft) return;
    setError(null);
    setBusy(true);
    try {
      const cRes = await fetch(`/scenarios/${draft.scenario_id}/confirm`, { method: "POST" });
      if (!cRes.ok) throw new Error(await cRes.text());
      const aRes = await fetch(`/scenarios/${draft.scenario_id}/analyse`, { method: "POST" });
      if (!aRes.ok) throw new Error(await aRes.text());
      setResult(await aRes.json());
      await refreshScenarios();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="page-header">
        <h2 className="page-title">Import</h2>
        {scenarios.length > 0 && (
          <select id="scenario-picker" className="select-input" aria-label="Saved scenarios">
            {scenarios.map((s) => (
              <option key={s.scenario_id} value={s.scenario_id}>
                {s.name}
              </option>
            ))}
          </select>
        )}
      </div>

      <div
        className="dropzone"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          void handleUpload(e.dataTransfer.files[0]);
        }}
      >
        <p style={{ margin: "0 0 12px", fontWeight: 600 }}>Upload a scenario file</p>
        <input
          type="file"
          aria-label="Upload scenario dataset"
          accept=".csv,.tsv,.json,.npy,.npz,.xlsx,.tif,.tiff,.nc"
          onChange={(e) => void handleUpload(e.target.files?.[0])}
        />
      </div>

      {error && <div className="notice-error">{error}</div>}

      {draft && (
        <section className="card">
          <div className="card-header">
            <h3 className="card-title" style={{ margin: 0 }}>{draft.scenario_id}</h3>
            <button
              className="btn btn-primary"
              disabled={busy}
              onClick={() => void handleAnalyse()}
            >
              {busy ? "Analysing" : "Run Analysis"}
            </button>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Mapped To</th>
                  <th>Unit</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {draft.mappings.map((m) => (
                  <tr key={m.raw_column}>
                    <td className="mono">{m.raw_column}</td>
                    <td>{m.canonical_name ?? "unmapped"}</td>
                    <td className="mono">{m.detected_unit}</td>
                    <td>
                      <span className={`pill ${m.needs_confirmation ? "pill-warn" : "pill-ok"}`}>
                        {m.needs_confirmation ? "Review" : "OK"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {result && (
        <section className="card">
          <div className="split-sim">
            <div>
              <div className="canvas-frame">
                <canvas ref={canvasRef} className="sim-canvas" />
              </div>
              <div className="legend">
                <span className="legend-item"><span className="swatch" style={{ background: "#f1f5f9" }} /> Low risk</span>
                <span className="legend-item"><span className="swatch" style={{ background: "#b43c0f" }} /> High risk</span>
              </div>
            </div>
            <div>
              <div className="card-header">
                <h3 className="card-title" style={{ margin: 0 }}>
                  {result.prediction.expected_burned_ha_6h} ha expected
                </h3>
                <span className="pill pill-neutral">Drift: {result.drift.overall_status}</span>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Strategy</th>
                      <th className="num">Burned (ha)</th>
                      <th className="num">Drops</th>
                      <th className="num">Reduction</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(result.strategy_kpis).map(([sid, k]) => (
                      <tr key={sid}>
                        <td><strong>{LABELS[sid] ?? sid}</strong></td>
                        <td className="num mono">{k.mean_burned_ha}</td>
                        <td className="num mono">{k.mean_drops}</td>
                        <td className="num">
                          <span className="pill pill-ok">{k.reduction_vs_B0_pct}%</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div style={{ marginTop: 14 }}>
                <a
                  className="link-btn"
                  href={`/reports/${result.scenario_id}_report`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Open Report
                </a>
              </div>
            </div>
          </div>
        </section>
      )}
    </>
  );
}
