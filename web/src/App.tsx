import { useState } from "react";
import { DataTab } from "./components/DataTab";
import { LivePredictTab } from "./components/LivePredictTab";
import { ScorecardTab } from "./components/ScorecardTab";
import { SimulateTab } from "./components/SimulateTab";
import { WhatIfTab } from "./components/WhatIfTab";
import { BlackoutWorkbench } from "./pages/BlackoutWorkbench";
import { ScenarioImport } from "./pages/ScenarioImport";

type TabId =
  | "situation"
  | "forecast"
  | "predict"
  | "simulate"
  | "scorecard"
  | "whatif"
  | "data"
  | "import";

const TABS: { id: TabId; label: string }[] = [
  { id: "situation", label: "Situation" },
  { id: "forecast", label: "Forecast" },
  { id: "predict", label: "Live Predict" },
  { id: "simulate", label: "Response" },
  { id: "scorecard", label: "Review" },
  { id: "whatif", label: "What-If" },
  { id: "data", label: "Data" },
  { id: "import", label: "Import" },
];

export function App() {
  const [tab, setTab] = useState<TabId>("situation");

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-row">
            <div className="brand-group">
              <h1 className="brand-title">
                <span className="brand-mark" aria-hidden="true" />
                Prometheus
              </h1>
              <span className="brand-subtitle">
                Predictive Remote Observation and Monitoring for Environmental Threats, Wildfire Early Warning and Understanding Systems
              </span>
            </div>
            <span className="status-badge">
              <span className="status-dot" /> Offline Ready
            </span>
          </div>
          <nav className="tab-bar" aria-label="Primary navigation">
            {TABS.map((item) => (
              <button
                key={item.id}
                className={`tab-btn${tab === item.id ? " active" : ""}`}
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="main-content">
        {tab === "situation" && <BlackoutWorkbench mode="situation" />}
        {tab === "forecast" && <BlackoutWorkbench mode="forecast" />}
        {tab === "predict" && <LivePredictTab />}
        {tab === "simulate" && <SimulateTab />}
        {tab === "scorecard" && <ScorecardTab />}
        {tab === "whatif" && <WhatIfTab />}
        {tab === "data" && <DataTab />}
        {tab === "import" && <ScenarioImport />}
      </main>

      <footer className="footer">
        <span>Prometheus v1.0.0 · Decision support only, not validated for life-safety use</span>
        <span>Zero network calls · 64×64 grid · 100 m/cell · 10 min/step</span>
      </footer>
    </div>
  );
}
