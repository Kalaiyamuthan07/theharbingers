import { useEffect, useRef, useState } from "react";

interface BlackoutForecastData {
  scenario_id: string;
  checkpoint: number;
  p_active_now: number[][];
  p_affected_now: number[][];
  p_new_30: number[][];
  p_new_60: number[][];
  p_affected_30: number[][];
  p_affected_60: number[][];
  observed_count: number[][];
  sources: Record<string, { source_id: string; false_alarm_rate: number; miss_rate: number; n_obs: number; flagged_count: number }>;
  summary: {
    expected_active_now_ha: number;
    expected_affected_now_ha: number;
    expected_new_30_ha: number;
    expected_new_60_ha: number;
    unobserved_cells: number;
    observed_cells: number;
  };
  truth_available: boolean;
  truth_affected_now?: number[][];
  truth_burning_now?: number[][];
}

function fireColor(p: number): string {
  if (p < 0.05) return "#f7f8f7";
  if (p < 0.25) return "#f6e7a1";
  if (p < 0.55) return "#ee9b2f";
  if (p < 0.80) return "#c4341c";
  return "#6e1410";
}

function drawBlackoutMap(
  canvas: HTMLCanvasElement | null,
  probs: number[][],
  observed: number[][],
  showHatch: boolean
) {
  if (!canvas || !probs.length) return;
  const h = probs.length;
  const w = probs[0].length;
  const s = 8;
  canvas.width = w * s;
  canvas.height = h * s;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      ctx.fillStyle = fireColor(probs[r][c]);
      ctx.fillRect(c * s, r * s, s, s);
      if (showHatch && observed[r][c] === 0) {
        ctx.strokeStyle = "rgba(23, 36, 43, 0.28)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(c * s, r * s + s);
        ctx.lineTo(c * s + s, r * s);
        ctx.stroke();
      }
    }
  }
}

export function BlackoutWorkbench({ mode }: { mode: "situation" | "forecast" }) {
  const [scenario, setScenario] = useState("CAL01");
  const [checkpoint, setCheckpoint] = useState(42);
  const [layer, setLayer] = useState<"active" | "affected" | "new30" | "new60">(
    mode === "forecast" ? "new60" : "affected"
  );
  const [showHatch, setShowHatch] = useState(true);
  const [data, setData] = useState<BlackoutForecastData | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [approved, setApproved] = useState(false);
  const [msgText, setMsgText] = useState("");
  const [parsedMsg, setParsedMsg] = useState<{
    raw_text: string;
    cell_id: string | null;
    state: string | null;
    source_id: string | null;
    direction: string | null;
    confidence: number | null;
    missing_fields: string[];
  } | null>(null);
  const [msgStatus, setMsgStatus] = useState<string | null>(null);
  const mainRef = useRef<HTMLCanvasElement | null>(null);
  const truthRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    setLayer(mode === "forecast" ? "new60" : "affected");
  }, [mode]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setErr(null);
    setApproved(false);
    void fetch(`/blackout/forecast/${scenario}/${checkpoint}`)
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return r.json();
      })
      .then((d: BlackoutForecastData) => {
        if (active) setData(d);
      })
      .catch((e) => {
        if (active) setErr(String(e));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [scenario, checkpoint]);

  useEffect(() => {
    if (!data) return;
    const grid =
      layer === "active"
        ? data.p_active_now
        : layer === "new30"
          ? data.p_new_30
          : layer === "new60"
            ? data.p_new_60
            : data.p_affected_now;
    drawBlackoutMap(mainRef.current, grid, data.observed_count, showHatch);
    if (data.truth_available && data.truth_affected_now) {
      drawBlackoutMap(truthRef.current, data.truth_affected_now, data.observed_count, false);
    }
  }, [data, layer, showHatch]);

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="page-header">
        <div>
          <h2 className="page-title">
            {mode === "situation"
              ? "Situation — Estimated fire state"
              : "Forecast — Chance of new fire (+30 / +60 min)"}
          </h2>
          <p className="page-desc">
            Unobserved cells are shown with a grey diagonal hatch. Uncertainty is never hidden.
          </p>
        </div>
        <div className="controls-row">
          <select
            className="select-input"
            aria-label="Scenario"
            value={scenario}
            onChange={(e) => setScenario(e.target.value)}
          >
            <option value="CAL01">CAL01 (labelled calibration)</option>
            <option value="BLIND01">BLIND01 (frozen blind run)</option>
            <option value="BLIND02">BLIND02 (frozen blind run)</option>
          </select>
          <select
            className="select-input"
            aria-label="Checkpoint step"
            value={checkpoint}
            onChange={(e) => setCheckpoint(Number(e.target.value))}
          >
            {[18, 30, 42, 54, 66].map((ck) => (
              <option key={ck} value={ck}>
                Step {ck} ({ck * 10} min)
              </option>
            ))}
          </select>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
            <input
              type="checkbox"
              checked={showHatch}
              onChange={(e) => setShowHatch(e.target.checked)}
            />
            Hatch unobserved
          </label>
        </div>
      </div>

      {err && <div className="notice-error">{err}</div>}

      <div className="blackout-layout">
        {/* Left: Sources panel */}
        <aside className="card" style={{ marginBottom: 0 }}>
          <h3 className="card-title">Sources</h3>
          {data ? (
            <div style={{ display: "grid", gap: 10 }}>
              {Object.values(data.sources).map((s) => (
                <div key={s.source_id} className="source-row">
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                    <span>{s.source_id}</span>
                    <span className={s.false_alarm_rate > 0.2 ? "pill pill-warn" : "pill pill-ok"}>
                      {s.false_alarm_rate > 0.2 ? "Noisy" : "Reliable"}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                    False alarm: {(s.false_alarm_rate * 100).toFixed(1)}% · Miss:{" "}
                    {(s.miss_rate * 100).toFixed(1)}% · Flagged: {s.flagged_count}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: 12 }}>Loading source stats…</p>
          )}
        </aside>

        {/* Center: 64x64 Map */}
        <section className="card" style={{ marginBottom: 0 }}>
          <div className="card-header">
            <div className="segmented" role="group" aria-label="Map layer">
              <button className={`seg-btn${layer === "active" ? " active" : ""}`} onClick={() => setLayer("active")}>Active now</button>
              <button className={`seg-btn${layer === "affected" ? " active" : ""}`} onClick={() => setLayer("affected")}>Affected now</button>
              <button className={`seg-btn${layer === "new30" ? " active" : ""}`} onClick={() => setLayer("new30")}>New +30 min</button>
              <button className={`seg-btn${layer === "new60" ? " active" : ""}`} onClick={() => setLayer("new60")}>New +60 min</button>
            </div>
            {loading && <span style={{ fontSize: 12, color: "var(--muted)" }}>Loading checkpoint…</span>}
          </div>

          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
            <div>
              <div className="canvas-frame">
                <canvas ref={mainRef} className="sim-canvas" aria-label="64 by 64 fire probability map" />
              </div>
              <div className="legend">
                <span className="legend-item"><span className="swatch" style={{ background: "#f6e7a1" }} /> Low</span>
                <span className="legend-item"><span className="swatch" style={{ background: "#ee9b2f" }} /> Moderate</span>
                <span className="legend-item"><span className="swatch" style={{ background: "#c4341c" }} /> High</span>
                <span className="legend-item"><span className="swatch" style={{ background: "#6e1410" }} /> Very high</span>
                <span className="legend-item"><span className="swatch hatch-swatch" /> Unobserved</span>
              </div>
            </div>

            {data?.truth_available && (
              <div>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                  Ground truth (CAL01 replay only)
                </div>
                <div className="canvas-frame">
                  <canvas ref={truthRef} className="sim-canvas" aria-label="CAL01 ground truth map" />
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Right: Summary & Response */}
        <aside className="card" style={{ marginBottom: 0 }}>
          <h3 className="card-title">Summary & action</h3>
          {data ? (
            <div style={{ display: "grid", gap: 10 }}>
              <div className="kv-row"><span>Expected active now</span><strong className="mono">{data.summary.expected_active_now_ha} ha</strong></div>
              <div className="kv-row"><span>Expected affected now</span><strong className="mono">{data.summary.expected_affected_now_ha} ha</strong></div>
              <div className="kv-row"><span>Expected new (+30 min)</span><strong className="mono">{data.summary.expected_new_30_ha} ha</strong></div>
              <div className="kv-row"><span>Expected new (+60 min)</span><strong className="mono">{data.summary.expected_new_60_ha} ha</strong></div>
              <div className="kv-row"><span>Unobserved cells</span><strong className="mono">{data.summary.unobserved_cells}</strong></div>
              <div className="kv-row"><span>Observed cells</span><strong className="mono">{data.summary.observed_cells}</strong></div>
              <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10, marginTop: 4 }}>
                <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 8 }}>
                  Decision support only — not validated for live life-safety use.
                </div>
                <button
                  className="btn btn-primary"
                  style={{ width: "100%" }}
                  onClick={() => setApproved(true)}
                >
                  {approved ? "Plan approved for checkpoint" : "Approve dispatch plan"}
                </button>
                <a
                  className="btn"
                  style={{ width: "100%", marginTop: 6, textDecoration: "none" }}
                  href={`/blackout/export/${scenario}/${checkpoint}/geojson`}
                  download={`${scenario}_step${checkpoint}_forecast.geojson`}
                >
                  Export GeoJSON
                </a>
              </div>

              <div style={{ borderTop: "1px solid var(--border)", paddingTop: 10, marginTop: 4 }}>
                <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
                  Field radio message
                </div>
                <textarea
                  rows={2}
                  aria-label="Field radio message"
                  placeholder="e.g. DRONE_B reports flames at C2015 moving NE, 90%"
                  value={msgText}
                  onChange={(e) => setMsgText(e.target.value)}
                  style={{
                    width: "100%",
                    fontFamily: "var(--font-sans)",
                    fontSize: 12,
                    padding: 6,
                    border: "1px solid var(--border-strong)",
                    borderRadius: 4,
                    resize: "vertical"
                  }}
                />
                <button
                  className="btn"
                  style={{ width: "100%", marginTop: 6 }}
                  disabled={!msgText.trim()}
                  onClick={() => {
                    setMsgStatus(null);
                    void fetch("/reports/parse", {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({ text: msgText })
                    })
                      .then(async (r) => {
                        if (!r.ok) throw new Error(await r.text());
                        return r.json();
                      })
                      .then(setParsedMsg)
                      .catch((e) => setMsgStatus(String(e)));
                  }}
                >
                  Parse message
                </button>
                {parsedMsg && (
                  <div style={{ marginTop: 8, fontSize: 12, background: "var(--bg)", padding: 8, borderRadius: 4, border: "1px solid var(--border)" }}>
                    <div>Cell: <strong className="mono">{parsedMsg.cell_id ?? "unknown"}</strong></div>
                    <div>State: <strong>{parsedMsg.state ?? "unknown"}</strong></div>
                    <div>Source: <strong className="mono">{parsedMsg.source_id ?? "unknown"}</strong></div>
                    <div>Direction: <strong>{parsedMsg.direction ?? "—"}</strong></div>
                    {parsedMsg.missing_fields.length > 0 && (
                      <div style={{ color: "var(--warn)", marginTop: 4 }}>
                        Missing: {parsedMsg.missing_fields.join(", ")}
                      </div>
                    )}
                    <button
                      className="btn btn-primary"
                      style={{ width: "100%", marginTop: 6 }}
                      disabled={!parsedMsg.cell_id || !parsedMsg.state}
                      onClick={() => {
                        void fetch("/reports/confirm", {
                          method: "POST",
                          headers: { "Content-Type": "application/json" },
                          body: JSON.stringify({
                            scenario_id: scenario,
                            raw_text: parsedMsg.raw_text,
                            cell_id: parsedMsg.cell_id,
                            state: parsedMsg.state,
                            source_id: parsedMsg.source_id,
                            direction: parsedMsg.direction,
                            confidence: parsedMsg.confidence
                          })
                        })
                          .then(async (r) => {
                            if (!r.ok) throw new Error(await r.text());
                            setMsgStatus("Confirmed and logged.");
                            setParsedMsg(null);
                            setMsgText("");
                          })
                          .catch((e) => setMsgStatus(String(e)));
                      }}
                    >
                      Confirm & log report
                    </button>
                  </div>
                )}
                {msgStatus && <div style={{ fontSize: 12, color: "var(--ok)", marginTop: 6 }}>{msgStatus}</div>}
              </div>
            </div>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: 12 }}>Select a scenario checkpoint.</p>
          )}
        </aside>
      </div>
    </div>
  );
}
