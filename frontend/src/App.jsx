import { useEffect, useState } from "react";
import { getHealth } from "./api";
import LiveScoring from "./pages/LiveScoring.jsx";
import Historical from "./pages/Historical.jsx";
import ModelPerformance from "./pages/ModelPerformance.jsx";

const TABS = [
  { id: "live", label: "Live Scoring" },
  { id: "history", label: "Historical Analysis" },
  { id: "model", label: "Model Performance" },
];

export default function App() {
  const [tab, setTab] = useState("live");
  const [health, setHealth] = useState("checking");

  // Small status pill: is the API up and is the model loaded?
  useEffect(() => {
    const check = () =>
      getHealth()
        .then((h) => setHealth(h.model_available ? "online" : "no-model"))
        .catch(() => setHealth("offline"));
    check();
    const timer = setInterval(check, 15000);
    return () => clearInterval(timer);
  }, []);

  const status = {
    checking: { text: "Checking API...", cls: "" },
    online: { text: "API online · model loaded", cls: "ok" },
    "no-model": { text: "Model not trained", cls: "warn" },
    offline: { text: "API offline", cls: "bad" },
  }[health];

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <svg viewBox="0 0 24 24" className="brand-logo" aria-hidden="true">
              <path d="M12 2 4 5v6c0 5 3.4 9.4 8 11 4.6-1.6 8-6 8-11V5l-8-3Z" fill="#818cf8" />
              <path d="m8.5 12 2.5 2.5L16 9.5" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <div>
              <div className="brand-title">Fraud-Ring Risk Manager</div>
              <div className="brand-sub">Defense-only · every decision is advisory: allow, review or step-up</div>
            </div>
          </div>
          <span className={`status ${status.cls}`}>
            <span className="status-dot" />
            {status.text}
          </span>
        </div>

        <nav className="tabs">
          {TABS.map((t) => (
            <button key={t.id} className={`tab ${tab === t.id ? "tab-on" : ""}`} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="container">
        {tab === "live" && <LiveScoring />}
        {tab === "history" && <Historical />}
        {tab === "model" && <ModelPerformance />}
      </main>

      <footer className="footer">
        Razorpay AI Buildthon · Track 02: AI Risk Manager · Coordinated fraud-ring detection
      </footer>
    </div>
  );
}
