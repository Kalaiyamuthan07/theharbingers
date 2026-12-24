import { useEffect, useRef, useState } from "react";
import {
  drawFireMap,
  getJson,
  getJsonOrRecorded,
  type MapOrder,
  type MapRecon,
  type MapReport,
} from "../components/geoMap";
import { WindDial } from "../components/WindDial";

const CHECKPOINTS = [18, 30, 42, 54, 66];
const ROUTE_MS = 1600;

interface Order extends MapOrder {
  start_cell: string;
  target_cell: string;
  eta_steps: number;
  capacity_cells: number;
  reason: string;
}

interface Plan {
  orders?: Order[];
  recon_targets?: MapRecon[];
}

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
  uncertainty_now: number[][];
  wind: { speed_mps: number; from_deg: number } | null;
  source_offsets?: Record<string, number>;
  field_reports: (MapReport & { event_step: number })[];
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

/** Reading offset (0 to 1 scale) above which a source is shown as faulty. */
const FAULT_OFFSET = 0.06;
const isFaulty = (offset: number) => Math.abs(offset) >= FAULT_OFFSET;

function doubtColor(v: number): string {
  if (v < 0.03) return "#1b222a";
  if (v < 0.08) return "#24405e";
  if (v < 0.16) return "#3a72ad";
  return "#5aa9ff";
}

function fireColor(p: number): string {
  if (p < 0.05) return "#1b222a";
  if (p < 0.25) return "#4a3f1a";
  if (p < 0.50) return "#f5b700";
  if (p < 0.78) return "#ff7a1a";
  return "#ff4d1c";
}

export function BlackoutWorkbench({ mode }: { mode: "situation" | "forecast" }) {
  const [scenario, setScenario] = useState("BLIND02");
  const [checkpoint, setCheckpoint] = useState(18);
  const [layer, setLayer] = useState<"active" | "affected" | "new30" | "new60" | "doubt">(
    mode === "forecast" ? "new60" : "affected"
  );
  const [showHatch, setShowHatch] = useState(true);
  const [data, setData] = useState<BlackoutForecastData | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [approved, setApproved] = useState(false);
  const [orders, setOrders] = useState<Order[]>([]);
  const [recon, setRecon] = useState<MapRecon[]>([]);
  const [showPlan, setShowPlan] = useState(true);
  const [recorded, setRecorded] = useState(false);
  const [planLoading, setPlanLoading] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [ordersErr, setOrdersErr] = useState<string | null>(null);
  const [msgText, setMsgText] = useState("");
  const [parsedMsg, setParsedMsg] = useState<{
    raw_text: string;
    cell_id: string | null;
    state: string | null;
    source_id: string | null;
    direction: string | null;
    confidence: number | null;
    event_step: number | null;
    missing_fields: string[];
  } | null>(null);
  const [msgStatus, setMsgStatus] = useState<string | null>(null);
  const offsetOf = (id: string) => data?.source_offsets?.[id] ?? 0;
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
    void getJsonOrRecorded<BlackoutForecastData>(
      `/blackout/forecast/${scenario}/${checkpoint}`,
      `/demo/blackout/${scenario}_${checkpoint}_forecast.json`
    )
      .then(({ data: d, isRecorded }) => {
        if (!active) return;
        setData(d);
        setRecorded(isRecorded);
      })
      .catch((e: Error) => {
        if (active) setErr(e.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    setPlanLoading(true);
    void getJsonOrRecorded<Plan>(
      `/blackout/plan/${scenario}/${checkpoint}`,
      `/demo/blackout/${scenario}_${checkpoint}_plan.json`
    )
      .then(({ data: d }) => {
        if (!active) return;
        setOrders(d.orders ?? []);
        setRecon(d.recon_targets ?? []);
        setOrdersErr(null);
      })
      .catch((e: Error) => {
        if (!active) return;
        setOrders([]);
        setRecon([]);
        setOrdersErr(e.message);
      })
      .finally(() => {
        if (active) setPlanLoading(false);
      });
    return () => {
      active = false;
    };
  }, [scenario, checkpoint, refresh]);

  useEffect(() => {
    if (!playing || loading || planLoading) return;
    const id = window.setTimeout(() => {
      const next = CHECKPOINTS[CHECKPOINTS.indexOf(checkpoint) + 1];
      if (next === undefined) setPlaying(false);
      else setCheckpoint(next);
    }, ROUTE_MS + 1200);
    return () => window.clearTimeout(id);
  }, [playing, loading, planLoading, checkpoint]);

  useEffect(() => {
    if (!data) return;
    const grid =
      layer === "active"
        ? data.p_active_now
        : layer === "new30"
          ? data.p_new_30
          : layer === "new60"
            ? data.p_new_60
            : layer === "doubt"
              ? data.uncertainty_now
              : data.p_affected_now;
    const draw = (progress: number) =>
      drawFireMap(
        mainRef.current,
        grid,
        layer === "doubt" ? doubtColor : fireColor,
        showHatch ? data.observed_count : null,
        { ...(showPlan ? { orders, recon } : {}), reports: data.field_reports },
        progress
      );
    if (data.truth_available && data.truth_affected_now) {
      drawFireMap(
        truthRef.current,
        layer === "active" && data.truth_burning_now
          ? data.truth_burning_now
          : data.truth_affected_now,
        fireColor,
        null
      );
    }
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!showPlan || !orders.length || still) {
      draw(1);
      return;
    }
    let frame = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - t0) / ROUTE_MS);
      draw(t);
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [data, layer, showHatch, showPlan, orders, recon]);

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
            Rebuilt only from sensor packets that had arrived by this step. Hatched cells have never
            been observed.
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
            <option value="BLIND01">BLIND01 (blind, no truth)</option>
            <option value="BLIND02">BLIND02 (blind, no truth)</option>
          </select>
          <select
            className="select-input"
            aria-label="Checkpoint step"
            value={checkpoint}
            onChange={(e) => setCheckpoint(Number(e.target.value))}
          >
            {CHECKPOINTS.map((ck) => (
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
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
            <input
              type="checkbox"
              checked={showPlan}
              onChange={(e) => setShowPlan(e.target.checked)}
            />
            Show plan
          </label>
          <button
            className="btn btn-primary"
            onClick={() => {
              if (!playing && checkpoint === 66) setCheckpoint(18);
              setPlaying((p) => !p);
            }}
          >
            {playing ? "Pause" : "Play timeline"}
          </button>
        </div>
      </div>

      {err && <div className="notice-error" role="alert">{err}</div>}
      {recorded && (
        <div className="notice-recorded" role="status">
          Recorded run. The API is offline, so field reports cannot change this map.
        </div>
      )}

      <div className="blackout-layout">
        {/* Left: Sources panel */}
        <aside className="card" style={{ marginBottom: 0 }}>
          {data?.wind && <WindDial fromDeg={data.wind.from_deg} speed={data.wind.speed_mps} />}
          <h3 className="card-title">Sources</h3>
          {data ? (
            <div style={{ display: "grid", gap: 10 }}>
              {Object.values(data.sources).map((s) => (
                <div key={s.source_id} className="source-row">
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                    <span>{s.source_id}</span>
                    <span className={isFaulty(offsetOf(s.source_id)) ? "pill pill-warn" : "pill pill-ok"}>
                      {isFaulty(offsetOf(s.source_id)) ? "Fault" : "Normal"}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                    {isFaulty(offsetOf(s.source_id))
                      ? `Reading ${Math.abs(offsetOf(s.source_id) * 100).toFixed(0)} points too ${
                          offsetOf(s.source_id) > 0 ? "hot" : "cold"
                        }. Corrected in this estimate.`
                      : "Reads as expected on ground that is not burning."}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: 12 }}>Loading source stats…</p>
          )}
        </aside>

        {/* Center: 64x64 Map */}
        <section className="card panel-live" style={{ marginBottom: 0 }}>
          <div className="map-caption-bar">
            <span>{mode === "forecast" ? "FORECAST" : "SITUATION"} · {scenario}</span>
            <span style={{ display: "inline-flex", gap: 8, alignItems: "center" }}>
              <span className={`prov-stamp ${scenario === "CAL01" ? "prov-org" : ""}`}>
                {scenario === "CAL01" ? "ORG" : "BLIND"}
              </span>
              <span>STEP {String(checkpoint).padStart(3, "0")} / 072</span>
            </span>
          </div>
          <div className="card-header">
            <div className="segmented" role="group" aria-label="Map layer">
              <button className={`seg-btn${layer === "active" ? " active" : ""}`} onClick={() => setLayer("active")}>Active now</button>
              <button className={`seg-btn${layer === "affected" ? " active" : ""}`} onClick={() => setLayer("affected")}>Affected now</button>
              <button className={`seg-btn${layer === "new30" ? " active" : ""}`} onClick={() => setLayer("new30")}>New +30m</button>
              <button className={`seg-btn${layer === "new60" ? " active" : ""}`} onClick={() => setLayer("new60")}>New +60m</button>
              <button className={`seg-btn${layer === "doubt" ? " active" : ""}`} onClick={() => setLayer("doubt")}>Uncertainty</button>
            </div>
            {loading && <span className="mono" style={{ fontSize: 11, color: "var(--accent-signal)" }}>LOADING…</span>}
          </div>

          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start" }}>
            <div>
              <div className="canvas-frame">
                <canvas ref={mainRef} className="sim-canvas" aria-label="64 by 64 fire probability map" />
              </div>
              <div className="legend">
                {layer === "doubt" ? (
                  <>
                    <span className="legend-item"><span className="swatch" style={{ background: "#24405e" }} /> Some doubt</span>
                    <span className="legend-item"><span className="swatch" style={{ background: "#5aa9ff" }} /> Most doubt</span>
                  </>
                ) : (
                  <>
                    <span className="legend-item"><span className="swatch" style={{ background: "#4a3f1a" }} /> 5–25%</span>
                    <span className="legend-item"><span className="swatch" style={{ background: "#f5b700" }} /> 25–50%</span>
                    <span className="legend-item"><span className="swatch" style={{ background: "#ff7a1a" }} /> 50–78%</span>
                    <span className="legend-item"><span className="swatch" style={{ background: "#ff4d1c" }} /> Over 78%</span>
                  </>
                )}
                {showPlan && (
                  <>
                    <span className="legend-item"><span className="swatch" style={{ background: "#3fd2c7", borderRadius: "50%" }} /> Unit and route</span>
                    <span className="legend-item"><span className="swatch recon-swatch" /> Look here next</span>
                  </>
                )}
                <span className="legend-item"><span className="swatch hatch-swatch" /> Never observed</span>
              </div>
            </div>

            {data?.truth_available && (
              <div>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                  Ground truth: {layer === "active" ? "burning now" : "affected now"} (CAL01 only)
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
                <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
                  Dispatch orders (U1–U6)
                </div>
                {orders.some((o) => o.action_type === "hold") && (
                  <p style={{ fontSize: 12, margin: "0 0 8px" }}>
                    Held crews have no route with less than a 25% chance of meeting fire.
                  </p>
                )}
                {ordersErr && (
                  <div className="notice-error" style={{ marginBottom: 8 }}>
                    {ordersErr}
                  </div>
                )}
                {orders.length > 0 ? (
                  <div className="table-wrap" style={{ marginBottom: 8 }}>
                    <table className="data-table" style={{ fontSize: 11 }}>
                      <thead>
                        <tr>
                          <th>Unit</th>
                          <th>Target</th>
                          <th>Action</th>
                          <th className="num">ETA</th>
                        </tr>
                      </thead>
                      <tbody>
                        {orders.map((o) => (
                          <tr key={o.unit_id} title={o.reason}>
                            <td className="mono"><strong>{o.unit_id}</strong></td>
                            <td className="mono">{o.target_cell}</td>
                            <td>{o.action_type === "hold" ? <span className="pill pill-warn">Hold</span> : o.action_type}</td>
                            <td className="num mono">{o.eta_steps} st</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  !ordersErr && (
                    <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 8 }}>
                      {planLoading ? "Working out crew orders…" : "No dispatch orders for this checkpoint."}
                    </div>
                  )
                )}
                <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 8 }}>
                  Decision support only — not validated for live life-safety use.
                </div>
                <button
                  className="btn btn-primary"
                  style={{ width: "100%" }}
                  disabled={orders.length === 0}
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
                    <div>Observed at step: <strong className="mono">{parsedMsg.event_step ?? checkpoint}</strong></div>
                    {parsedMsg.missing_fields.length > 0 && (
                      <div style={{ color: "var(--warn)", marginTop: 4 }}>
                        Missing: {parsedMsg.missing_fields.join(", ")}
                      </div>
                    )}
                    <button
                      className="btn btn-primary"
                      style={{ width: "100%", marginTop: 6 }}
                      disabled={!parsedMsg.cell_id || !parsedMsg.state || parsedMsg.state === "unknown"}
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
                            confidence: parsedMsg.confidence,
                            event_step: parsedMsg.event_step ?? checkpoint
                          })
                        })
                          .then(async (r) => {
                            if (!r.ok) throw new Error(await r.text());
                            setMsgStatus("Confirmed. The map now includes this report.");
                            setRefresh((n) => n + 1);
                            setParsedMsg(null);
                            setMsgText("");
                          })
                          .catch((e) => setMsgStatus(String(e)));
                      }}
                    >
                      Confirm and update map
                    </button>
                  </div>
                )}
                {data.field_reports.length > 0 && (
                  <div style={{ marginTop: 8, fontSize: 12 }}>
                    <strong>{data.field_reports.length}</strong> confirmed{" "}
                    {data.field_reports.length === 1 ? "report is" : "reports are"} shaping this map
                    ({data.field_reports.map((f) => f.cell_id).join(", ")}).
                    <button
                      className="btn"
                      style={{ width: "100%", marginTop: 6 }}
                      onClick={() => {
                        void getJson(`/reports/clear?scenario_id=${scenario}`, { method: "POST" })
                          .then(() => {
                            setMsgStatus("Reports withdrawn.");
                            setRefresh((n) => n + 1);
                          })
                          .catch((e: Error) => setMsgStatus(e.message));
                      }}
                    >
                      Withdraw reports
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
