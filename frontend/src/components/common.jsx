import { fmtScore } from "../format";

// One place that defines how each decision looks everywhere in the UI.
export const ACTION_META = {
  allow: { label: "Allow", color: "#16a34a", soft: "#dcfce7" },
  review: { label: "Review", color: "#d97706", soft: "#fef3c7" },
  step_up: { label: "Step-up", color: "#dc2626", soft: "#fee2e2" },
};

export const REVIEW_AT = 0.5;
export const STEP_UP_AT = 0.8;

export function Badge({ action }) {
  const meta = ACTION_META[action] || ACTION_META.allow;
  return (
    <span className="badge" style={{ color: meta.color, background: meta.soft }}>
      <span className="badge-dot" style={{ background: meta.color }} />
      {meta.label}
    </span>
  );
}

export function Card({ title, subtitle, right, children, className = "" }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <header className="card-head">
          <div>
            {title && <h2 className="card-title">{title}</h2>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Metric({ label, value, hint, color }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <div className="metric-value" style={color ? { color } : undefined}>
        {value}
      </div>
      {hint && <div className="metric-hint">{hint}</div>}
    </div>
  );
}

export function Spinner({ text = "Loading..." }) {
  return (
    <div className="spinner-wrap">
      <div className="spinner" />
      <span>{text}</span>
    </div>
  );
}

export function ErrorBox({ message, onRetry }) {
  return (
    <div className="error-box">
      <strong>Something went wrong.</strong> {message}
      {onRetry && (
        <button className="btn btn-ghost btn-sm" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Empty({ children }) {
  return <div className="empty">{children}</div>;
}

export function Chip({ active, onClick, children, color }) {
  return (
    <button
      type="button"
      className={`chip ${active ? "chip-on" : ""}`}
      style={active && color ? { background: color, borderColor: color } : undefined}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

// Small inline bar used in tables: the risk score as a filled bar plus number.
export function RiskBar({ score }) {
  const value = Math.max(0, Math.min(1, Number(score)));
  const color =
    value >= STEP_UP_AT ? ACTION_META.step_up.color : value >= REVIEW_AT ? ACTION_META.review.color : ACTION_META.allow.color;
  return (
    <div className="riskbar">
      <div className="riskbar-track">
        <div className="riskbar-fill" style={{ width: `${value * 100}%`, background: color }} />
      </div>
      <span className="riskbar-num">{fmtScore(value)}</span>
    </div>
  );
}

// Big gauge for the latest decision: green / amber / red zones with a marker.
export function Gauge({ score }) {
  const value = Math.max(0, Math.min(1, Number(score) || 0));
  return (
    <div className="gauge">
      <div className="gauge-bar">
        <div className="gauge-zone" style={{ width: `${REVIEW_AT * 100}%`, background: ACTION_META.allow.color }} />
        <div
          className="gauge-zone"
          style={{ width: `${(STEP_UP_AT - REVIEW_AT) * 100}%`, background: ACTION_META.review.color }}
        />
        <div
          className="gauge-zone"
          style={{ width: `${(1 - STEP_UP_AT) * 100}%`, background: ACTION_META.step_up.color }}
        />
        <div className="gauge-marker" style={{ left: `${value * 100}%` }} />
      </div>
      <div className="gauge-scale">
        <span>0</span>
        <span style={{ left: `${REVIEW_AT * 100}%` }}>0.50 review</span>
        <span style={{ left: `${STEP_UP_AT * 100}%` }}>0.80 step-up</span>
        <span style={{ right: 0 }}>1</span>
      </div>
    </div>
  );
}
