import { useEffect, useState } from "react";
import { getJsonOrRecorded } from "./geoMap";

interface DriftFeature {
  psi: number;
  status: string;
  ref_mean: number;
  cur_mean: number;
}

interface ScenarioQuality {
  thermal_packets: number;
  weather_packets: number;
  duplicates_removed: Record<string, number>;
  thermal_percent_converted: number;
  wind_kmh_converted: number;
  thermal_flags: Record<string, number>;
  weather_flags: Record<string, number>;
  usable_thermal_pct: number;
  drift_vs_cal01?: { features: Record<string, DriftFeature> };
}

interface QualityReport {
  scenarios: Record<string, ScenarioQuality>;
}

const DEFECT_ROWS: [string, (q: ScenarioQuality) => number | string][] = [
  ["Thermal packets after cleaning", (q) => q.thermal_packets],
  ["Usable thermal readings", (q) => `${q.usable_thermal_pct}%`],
  ["Duplicate packets removed", (q) => q.duplicates_removed.thermal + q.duplicates_removed.weather],
  ["Percent readings converted to fraction", (q) => q.thermal_percent_converted],
  ["Wind speeds converted from km/h", (q) => q.wind_kmh_converted],
  ["Missing thermal values", (q) => q.thermal_flags.missing ?? 0],
  ["-999 placeholder values", (q) => q.thermal_flags["sentinel_-999"] ?? 0],
  ["Impossible thermal values", (q) => q.thermal_flags.out_of_range ?? 0],
  ["Arrived 80 or more minutes late", (q) => q.thermal_flags.long_delay ?? 0],
  ["Invalid wind directions", (q) => q.weather_flags.wind_dir_invalid ?? 0],
];

export function DataTab() {
  const [report, setReport] = useState<QualityReport | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    void getJsonOrRecorded<QualityReport>("/data/quality", "/demo/data_quality.json")
      .then(({ data }) => setReport(data))
      .catch((e: Error) => setErr(e.message));
  }, []);

  const scenarios = Object.entries(report?.scenarios ?? {});
  const drifted = scenarios.filter(([, q]) => q.drift_vs_cal01);
  const features = Object.keys(drifted[0]?.[1].drift_vs_cal01?.features ?? {});

  return (
    <>
      <div className="page-header">
        <div>
          <h2 className="page-title">Data quality and drift</h2>
          <p className="page-desc">
            Defects found in the organiser packets. Bad readings are flagged and kept out of the
            estimate, never silently dropped.
          </p>
        </div>
      </div>

      {err && <div className="notice-error" role="alert">{err}</div>}
      {!report && !err && <p>Loading data report…</p>}

      {report && (
        <>
          <div className="card">
            <h3 className="card-title">Packet defects by scenario</h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Check</th>
                    {scenarios.map(([sid]) => <th key={sid} className="num">{sid}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {DEFECT_ROWS.map(([label, get]) => (
                    <tr key={label}>
                      <td>{label}</td>
                      {scenarios.map(([sid, q]) => (
                        <td key={sid} className="num mono">{get(q).toLocaleString()}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <h3 className="card-title">Drift from CAL01 (population stability index)</h3>
            <p className="page-desc">
              The filter is tuned on CAL01, so this shows where the blind feeds differ. Below 0.10 is
              low and above 0.25 is high.
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    {drifted.map(([sid]) => <th key={sid} className="num">{sid}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {features.map((name) => (
                    <tr key={name}>
                      <td>{name.replaceAll("_", " ")}</td>
                      {drifted.map(([sid, q]) => {
                        const f = q.drift_vs_cal01!.features[name];
                        return (
                          <td key={sid} className="num mono">
                            {f.psi.toFixed(3)}{" "}
                            <span className={`pill ${f.status === "low" ? "pill-ok" : "pill-warn"}`}>
                              {f.status}
                            </span>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </>
  );
}
