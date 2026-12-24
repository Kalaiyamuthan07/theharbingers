import { useEffect, useRef, useState } from "react";
import {
  MissionRunResponse,
  UploadResponse,
  runMission,
  uploadMissionFile
} from "../api/client";

export function MissionDay() {
  const [upload, setUpload] = useState<UploadResponse | null>(null);
  const [result, setResult] = useState<MissionRunResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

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
        const red = Math.round(30 + 225 * p);
        const green = Math.round(41 + 120 * p * (1 - p));
        const blue = Math.round(59 * (1 - p));
        ctx.fillStyle = `rgb(${red},${green},${blue})`;
        ctx.fillRect(c * scale, r * scale, scale, scale);
      }
    }
  }, [result]);

  async function handleFile(file: File | undefined) {
    if (!file) return;
    setError(null);
    setBusy(true);
    setResult(null);
    try {
      const up = await uploadMissionFile(file);
      setUpload(up);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleRun() {
    if (!upload) return;
    setError(null);
    setBusy(true);
    try {
      const res = await runMission(upload.source_file, "mission_day_live");
      setResult(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  const cardStyle: React.CSSProperties = {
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
          <h1 style={{ margin: 0, color: "#fb923c" }}>Fireline — Mission Day</h1>
          <p style={{ margin: "4px 0 0", color: "#94a3b8" }}>
            12th-hour organizer data intake, schema review, prediction, and paired B0 / B2 / O3 response
          </p>
        </div>
        <span style={{ background: "#065f46", color: "#d1fae5", padding: "6px 12px", borderRadius: 6, fontWeight: 600, fontSize: 13 }}>
          OFFLINE OK
        </span>
      </header>

      <section
        style={{ ...cardStyle, borderStyle: "dashed", textAlign: "center" }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          void handleFile(e.dataTransfer.files[0]);
        }}
      >
        <p style={{ marginTop: 0 }}>Drop organizer CSV / TSV / JSON / NPY / NPZ file here</p>
        <input
          type="file"
          accept=".csv,.tsv,.json,.npy,.npz"
          onChange={(e) => void handleFile(e.target.files?.[0])}
        />
      </section>

      {error && (
        <div style={{ ...cardStyle, borderColor: "#ef4444", color: "#fecaca" }}>{error}</div>
      )}

      {upload && (
        <section style={cardStyle}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 style={{ margin: 0 }}>Schema Mapping Confirmation</h2>
            <button
              disabled={busy}
              onClick={() => void handleRun()}
              style={{
                background: "#ea580c",
                color: "#fff",
                border: "none",
                borderRadius: 6,
                padding: "8px 16px",
                fontWeight: 600,
                cursor: "pointer"
              }}
            >
              {busy ? "Running pipeline..." : "Confirm & Run Mission"}
            </button>
          </div>
          <table style={{ width: "100%", borderCollapse: "collapse", marginTop: 12, fontSize: 14 }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #475569" }}>
                <th style={{ padding: 6 }}>Raw Column</th>
                <th style={{ padding: 6 }}>Canonical</th>
                <th style={{ padding: 6 }}>Confidence</th>
                <th style={{ padding: 6 }}>Unit</th>
                <th style={{ padding: 6 }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {upload.mappings.map((m) => (
                <tr key={m.raw_column} style={{ borderBottom: "1px solid #334155" }}>
                  <td style={{ padding: 6 }}>{m.raw_column}</td>
                  <td style={{ padding: 6 }}>{m.canonical_name ?? "unmapped"}</td>
                  <td style={{ padding: 6 }}>{m.confidence}</td>
                  <td style={{ padding: 6 }}>{m.detected_unit}</td>
                  <td style={{ padding: 6, color: m.needs_confirmation ? "#facc15" : "#4ade80" }}>
                    {m.needs_confirmation ? "Review" : "OK"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {result && (
        <>
          <section style={{ ...cardStyle, display: "grid", gridTemplateColumns: "1fr 1.4fr", gap: 20 }}>
            <div>
              <h2 style={{ marginTop: 0 }}>+6h Burn Probability</h2>
              <canvas ref={canvasRef} style={{ borderRadius: 6, border: "1px solid #475569", imageRendering: "pixelated" }} />
              <p style={{ color: "#cbd5e1", fontSize: 14 }}>
                Expected: <b>{result.prediction.expected_burned_ha_6h} ha</b> (P10–P90: {result.prediction.p10_burned_ha_6h}–{result.prediction.p90_burned_ha_6h} ha)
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
              <div style={{ marginTop: 14 }}>
                <a
                  href="/reports/mission_report"
                  target="_blank"
                  rel="noreferrer"
                  style={{ color: "#38bdf8", fontWeight: 600 }}
                >
                  Open Printable HTML Report ↗
                </a>
              </div>
            </div>
          </section>

          <section style={cardStyle}>
            <h3 style={{ marginTop: 0 }}>Timestamped Execution Log</h3>
            <ul style={{ margin: 0, paddingLeft: 18, color: "#cbd5e1", fontSize: 13 }}>
              {result.timestamped_log.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
