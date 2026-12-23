import { useEffect, useState } from "react";

export function DataTab() {
  const [drift, setDrift] = useState<{
    drift?: {
      overall_status?: string;
      max_psi?: number;
      features?: Record<
        string,
        { psi: number; status: string; ref_mean: number; cur_mean: number }
      >;
    };
  } | null>(null);

  useEffect(() => {
    void fetch("/data/drift")
      .then((r) => r.json())
      .then(setDrift)
      .catch(() => {});
  }, []);

  const features = drift?.drift?.features ?? {};

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Data & Drift Monitoring</h2>
          <p className="page-desc">
            Population Stability Index (PSI) comparing incoming data against the training baseline.
          </p>
        </div>
        {drift?.drift?.overall_status && (
          <span
            className={`pill ${drift.drift.overall_status === "low" ? "pill-ok" : "pill-warn"}`}
          >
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
        <pre className="code-block" style={{ marginTop: 12 }}>
          {JSON.stringify(drift, null, 2)}
        </pre>
      </details>
    </>
  );
}
