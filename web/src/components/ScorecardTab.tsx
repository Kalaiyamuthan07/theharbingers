import { useEffect, useState } from "react";
import { STRATEGY_LABEL } from "./gridCanvas";

interface SuiteData {
  accuracy_eval?: {
    is_synthetic_holdout?: boolean;
    ignition?: Record<string, Record<string, number> | number>;
    spread?: {
      n_test_episodes?: number;
      horizons?: Record<string, Record<string, Record<string, number>>>;
    };
  };
  scenario_benchmark?: {
    n_seeds?: number;
    summary?: Record<string, Record<string, unknown>>;
  };
  robustness?: {
    perturbations?: string[];
    summary?: Record<string, Record<string, Record<string, number>>>;
  };
}

async function fetchJsonWithFallback<T>(
  apiUrl: string,
  demoUrl: string
): Promise<{ data: T; isDemo: boolean }> {
  try {
    const r = await fetch(apiUrl);
    const ct = r.headers.get("content-type") ?? "";
    if (r.ok && ct.includes("application/json")) {
      return { data: (await r.json()) as T, isDemo: false };
    }
  } catch {
    // Fall through to static recorded run.
  }
  const dr = await fetch(demoUrl);
  if (!dr.ok) {
    throw new Error(`Neither ${apiUrl} nor ${demoUrl} returned JSON`);
  }
  return { data: (await dr.json()) as T, isDemo: true };
}

export function ScorecardTab() {
  const [suite, setSuite] = useState<SuiteData | null>(null);
  const [pareto, setPareto] = useState<{ n_units: number; burned_area_ha: number }[]>([]);
  const [explain, setExplain] = useState<{ feature: string; importance: number }[]>([]);
  const [view, setView] = useState<"all" | "accuracy" | "scenarios">("all");
  const [horizon, setHorizon] = useState<"1h" | "3h" | "6h">("6h");
  const [demoMode, setDemoMode] = useState(false);

  useEffect(() => {
    void fetchJsonWithFallback<SuiteData>("/evaluate/suite", "/demo/eval_suite.json")
      .then(({ data, isDemo }) => {
        setSuite(data);
        if (isDemo) setDemoMode(true);
      })
      .catch(() => {});
    void fetchJsonWithFallback<{ curve?: { n_units: number; burned_area_ha: number }[] }>(
      "/pareto",
      "/demo/pareto.json"
    )
      .then(({ data, isDemo }) => {
        setPareto(data.curve ?? []);
        if (isDemo) setDemoMode(true);
      })
      .catch(() => {});
    void fetch("/explain/ignition")
      .then((r) => {
        const ct = r.headers.get("content-type") ?? "";
        if (!r.ok || !ct.includes("application/json")) return null;
        return r.json();
      })
      .then((b) => {
        if (b?.importances) setExplain(b.importances);
      })
      .catch(() => {});
  }, []);

  const ignObj = suite?.accuracy_eval?.ignition ?? {};
  const ignRows = Object.entries(ignObj).filter(
    ([k, v]) => k !== "n_test_samples" && typeof v === "object"
  ) as [string, Record<string, number>][];
  const spreadRows = suite?.accuracy_eval?.spread?.horizons?.[horizon] ?? {};
  const summary = suite?.scenario_benchmark?.summary ?? {};
  const maxPareto = Math.max(...pareto.map((p) => p.burned_area_ha), 1);
  const maxImp = Math.max(...explain.map((e) => e.importance), 0.01);
  const robSummary = suite?.robustness?.summary ?? {};

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Dual Evaluation Scorecard</h2>
          <p className="page-desc">
            Ready for both ML accuracy judging and operational scenario judging. Holdouts are
            flagged synthetic.
          </p>
        </div>
        <div className="controls-row">
          {demoMode && (
            <span className="pill pill-warn" role="status">
              RECORDED RUN · API OFFLINE
            </span>
          )}
          <div className="segmented">
            <button
              className={`seg-btn${view === "all" ? " active" : ""}`}
              onClick={() => setView("all")}
            >
              Both
            </button>
            <button
              className={`seg-btn${view === "accuracy" ? " active" : ""}`}
              onClick={() => setView("accuracy")}
            >
              Accuracy Eval
            </button>
            <button
              className={`seg-btn${view === "scenarios" ? " active" : ""}`}
              onClick={() => setView("scenarios")}
            >
              Scenario Eval
            </button>
          </div>
        </div>
      </div>

      {(view === "all" || view === "accuracy") && (
        <>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title" style={{ margin: 0 }}>
                Accuracy Eval — Ignition Risk Models
              </h3>
              <span className="pill pill-neutral">
                Holdout n={String(ignObj.n_test_samples ?? "—")} (synthetic)
              </span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">Accuracy</th>
                    <th className="num">F1</th>
                    <th className="num">AUROC</th>
                    <th className="num">PR-AUC</th>
                    <th className="num">Brier</th>
                    <th className="num">ECE</th>
                  </tr>
                </thead>
                <tbody>
                  {ignRows.map(([name, m]) => (
                    <tr key={name} className={name === "pytorch_ignition_mlp" ? "row-highlight" : ""}>
                      <td>
                        <strong>{name.replaceAll("_", " ")}</strong>
                      </td>
                      <td className="num mono">
                        <strong>{((m.accuracy ?? 0) * 100).toFixed(2)}%</strong>
                      </td>
                      <td className="num mono">{m.f1?.toFixed(3) ?? "—"}</td>
                      <td className="num mono">{m.auroc?.toFixed(4) ?? "—"}</td>
                      <td className="num mono">{m.pr_auc?.toFixed(4) ?? "—"}</td>
                      <td className="num mono">{m.brier?.toFixed(4) ?? "—"}</td>
                      <td className="num mono">{m.ece?.toFixed(4) ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="split-equal">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title" style={{ margin: 0 }}>
                  Accuracy Eval — Spread Forecast
                </h3>
                <div className="segmented">
                  {(["1h", "3h", "6h"] as const).map((h) => (
                    <button
                      key={h}
                      className={`seg-btn${horizon === h ? " active" : ""}`}
                      onClick={() => setHorizon(h)}
                    >
                      +{h}
                    </button>
                  ))}
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th className="num">Accuracy</th>
                      <th className="num">F1/Dice</th>
                      <th className="num">IoU</th>
                      <th className="num">Brier</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(spreadRows).map(([name, m]) => (
                      <tr key={name} className={name === "residual_unet" ? "row-highlight" : ""}>
                        <td>
                          <strong>{name.replaceAll("_", " ")}</strong>
                        </td>
                        <td className="num mono">{((m.accuracy ?? 0) * 100).toFixed(2)}%</td>
                        <td className="num mono">{m.dice_f1?.toFixed(3)}</td>
                        <td className="num mono">{m.iou?.toFixed(3)}</td>
                        <td className="num mono">{m.brier?.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Global Feature Importance</h3>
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
                <p style={{ color: "var(--muted)" }}>Loading feature attribution…</p>
              )}
            </div>
          </div>
        </>
      )}

      {(view === "all" || view === "scenarios") && (
        <>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title" style={{ margin: 0 }}>
                Scenario Eval — Paired Benchmark ({suite?.scenario_benchmark?.n_seeds ?? 0} Seeds)
              </h3>
              <span className="pill pill-neutral">95% Bootstrap CI · Wilcoxon</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th className="num">Mean Burned (ha)</th>
                    <th className="num">95% CI</th>
                    <th className="num">Contained</th>
                    <th className="num">Drops</th>
                    <th className="num">vs B0</th>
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
                      <tr key={sid} className={sid.startsWith("O") ? "row-highlight" : ""}>
                        <td>
                          <strong>{STRATEGY_LABEL[sid] ?? sid}</strong>
                        </td>
                        <td className="num mono">{ba ? ba.mean.toFixed(1) : "—"}</td>
                        <td className="num mono">
                          {ba ? `${ba.ci_low.toFixed(0)}–${ba.ci_high.toFixed(0)}` : "—"}
                        </td>
                        <td className="num">{Math.round(Number(m.contained_rate ?? 0) * 100)}%</td>
                        <td className="num mono">{dr ? dr.mean.toFixed(1) : "—"}</td>
                        <td className="num">
                          <span className={`pill ${red > 0 ? "pill-ok" : "pill-neutral"}`}>
                            {red > 0 ? `-${red}%` : "Baseline"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="split-equal">
            {Object.keys(robSummary).length > 0 && (
              <div className="card">
                <h3 className="card-title">Perturbation Robustness Matrix (Mean Burned ha)</h3>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Scenario</th>
                        {Object.keys(Object.values(robSummary)[0] ?? {}).map((s) => (
                          <th key={s} className="num">
                            {s}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(robSummary).map(([pert, strats]) => (
                        <tr key={pert}>
                          <td className="mono">{pert}</td>
                          {Object.values(strats).map((val, idx) => (
                            <td key={idx} className="num mono">
                              {typeof val === "object"
                                ? Number(val.mean_burned_ha ?? val.burned_area_ha ?? 0).toFixed(0)
                                : String(val)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {pareto.length > 0 && (
              <div className="card">
                <h3 className="card-title">Fleet Size Pareto Curve</h3>
                {pareto.map((p) => (
                  <div key={p.n_units} className="bar-row">
                    <span>
                      {p.n_units} unit{p.n_units > 1 ? "s" : ""}
                    </span>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${(p.burned_area_ha / maxPareto) * 100}%` }}
                      />
                    </div>
                    <span className="mono" style={{ textAlign: "right" }}>
                      {p.burned_area_ha} ha
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </>
  );
}
