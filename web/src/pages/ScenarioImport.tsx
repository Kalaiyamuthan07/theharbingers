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
  low_confidence_columns: string[];
}

interface ScenarioKpi {
  mean_burned_ha: number;
  contained_rate: number;
  mean_drops: number;
  mean_travel_m: number;
  reduction_vs_B0_pct: number;
}

interface AnalyseResult {
  scenario_id: string;
  drift: { overall_status: string; max_psi: number };
  prediction: {
    expected_burned_ha_6h: number;
    p10_burned_ha_6h: number;
    p90_burned_ha_6h: number;
  };
  strategy_kpis: Record<string, ScenarioKpi>;
  prob_grid_downsampled: number[][];
  timestamped_log: string[];
}

interface ScenarioEntry {
  scenario_id: string;
  name: string;
  source: string;
}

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
      /* offline dev before backend starts */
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
    const scale = 8;
    canvasRef.current.width = w * scale;
    canvasRef.current.height = h * scale;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const p = Math.max(0, Math.min(1, grid[r][c]));
        ctx.fillStyle = `rgb(${Math.round(30 + 225 * p)},${Math.round(41 + 120 * p * (1 - p))},${Math.round(59 * (1 - p))})`;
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

  async function handleConfirmAndAnalyse() {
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

  const card: React.CSSProperties = {
    background: "#1e293b",
    border: "1px solid #334155",
    borderRadius: 10,
    padding: 16,
    marginBottom: 16
  };

  return (
    <div style={{ maxWidth: 1080, margin: "0 auto", padding: 24 }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
        <div>
          <h1 style={{ margin: 0, color: "#fb923c" }}>Fireline — Scenario Import</h1>
          <p style={{ margin: "4px 0 0", color: "#94a3b8" }}>
            Import any region, user dataset, or organizer release with schema mapping, drift check, and paired comparison
          </p>
        </div>
        <span style={{ background: "#065f46", color: "#d1fae5", padding: "6px 12px", borderRadius: 6, fontWeight: 600, fontSize: 13 }}>
          OFFLINE OK
        </span>
      </header>

      <section style={card}>
        <label htmlFor="scenario-picker" style={{ fontWeight: 600, marginRight: 10 }}>
          Available Scenarios:
        </label>
        <select id="scenario-picker" style={{ background: "#0f172a", color: "#e2e8f0", padding: "6px 10px", borderRadius: 6 }}>
          {scenarios.map((s) => (
            <option key={s.scenario_id} value={s.scenario_id}>
              {s.name} ({s.source})
            </option>
          ))}
        </select>
      </section>

      <section
        style={{ ...card, borderStyle: "dashed", textAlign: "center" }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          void handleUpload(e.dataTransfer.files[0]);
        }}
      >
        <p style={{ marginTop: 0 }}>Drop CSV / TSV / JSON / NPY / NPZ / GeoTIFF / NetCDF (max 25 MB)</p>
        <input
          type="file"
          aria-label="Upload scenario dataset"
          accept=".csv,.tsv,.json,.npy,.npz,.xlsx,.tif,.tiff,.nc"
          onChange={(e) => void handleUpload(e.target.files?.[0])}
        />
      </section>

      {error && <div style={{ ...card, borderColor: "#ef4444", color: "#fecaca" }}>{error}</div>}

      {draft && (
        <section style={card}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 style={{ margin: 0 }}>Schema Mapping — {draft.scenario_id}</h2>
            <button
              disabled={busy}
              onClick={() => void handleConfirmAndAnalyse()}
              style={{ background: "#ea580c", color: "#fff", border: "none", borderRadius: 6, padding: "8px 16px", fontWeight: 600, cursor: "pointer" }}
            >
              {busy ? "Analysing..." : "Confirm & Analyse Scenario"}
            </button>
          </div>
          <table style={{ width: "100%", borderCollapse: "collapse", marginTop: 12, fontSize: 14 }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #475569" }}>
                <th style={{ padding: 6 }}>Raw Column</th>
                <th style={{ padding: 6 }}>Canonical</th>
                <th style={{ padding: 6 }}>Confidence</th>
                <th style={{ padding: 6 }}>Unit</th>
                <th style={{ padding: 6 }}>Review</th>
              </tr>
            </thead>
            <tbody>
              {draft.mappings.map((m) => (
                <tr key={m.raw_column} style={{ borderBottom: "1px solid #334155" }}>
                  <td style={{ padding: 6 }}>{m.raw_column}</td>
                  <td style={{ padding: 6 }}>{m.canonical_name ?? "unmapped"}</td>
                  <td style={{ padding: 6 }}>{m.confidence}</td>
                  <td style={{ padding: 6 }}>{m.detected_unit}</td>
                  <td style={{ padding: 6, color: m.needs_confirmation ? "#facc15" : "#4ade80" }}>
                    {m.needs_confirmation ? "Confirm" : "OK"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {result && (
        <section style={{ ...card, display: "grid", gridTemplateColumns: "1fr 1.4fr", gap: 20 }}>
          <div>
            <h2 style={{ marginTop: 0 }}>+6h Burn Probability</h2>
            <canvas ref={canvasRef} style={{ borderRadius: 6, border: "1px solid #475569", imageRendering: "pixelated" }} />
            <p style={{ fontSize: 14 }}>
              Expected: <b>{result.prediction.expected_burned_ha_6h} ha</b> (P10–P90: {result.prediction.p10_burned_ha_6h}–{result.prediction.p90_burned_ha_6h} ha)
              <br />
              Drift status (PSI): <b>{result.drift.overall_status}</b> (max={result.drift.max_psi})
            </p>
          </div>
          <div>
            <h2 style={{ marginTop: 0 }}>Paired Response (B0 vs B2 vs O3)</h2>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid #475569" }}>
                  <th style={{ padding: 6 }}>Strategy</th>
                  <th style={{ padding: 6 }}>Burned (ha)</th>
                  <th style={{ padding: 6 }}>Contained</th>
                  <th style={{ padding: 6 }}>Drops</th>
                  <th style={{ padding: 6 }}>vs B0</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(result.strategy_kpis).map(([sid, k]) => (
                  <tr key={sid} style={{ borderBottom: "1px solid #334155" }}>
                    <td style={{ padding: 6 }}><b>{sid}</b></td>
                    <td style={{ padding: 6 }}>{k.mean_burned_ha}</td>
                    <td style={{ padding: 6 }}>{Math.round(k.contained_rate * 100)}%</td>
                    <td style={{ padding: 6 }}>{k.mean_drops}</td>
                    <td style={{ padding: 6, color: "#4ade80" }}>-{k.reduction_vs_B0_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div style={{ marginTop: 12 }}>
              <a href={`/reports/${result.scenario_id}_report`} target="_blank" rel="noreferrer" style={{ color: "#38bdf8", fontWeight: 600 }}>
                Open Printable Scenario Report ↗
              </a>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
