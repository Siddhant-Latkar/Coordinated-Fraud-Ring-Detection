import { useCallback, useEffect, useState } from "react";
import { getLive, scoreTransaction } from "../api";
import { Badge, Card, Empty, ErrorBox, Gauge, Metric, RiskBar, Spinner } from "../components/common";
import { DecisionDonut, EscalationChart, RiskHistogram } from "../components/charts";
import { fmtMoney, fmtScore, fmtTime } from "../format";

const DEFAULT_FORM = {
  user_id: "live_user_001",
  device_id: "device_demo_001",
  ip_id: "ip_demo_001",
  merchant_id: "merchant_demo",
  amount: "500",
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export default function LiveScoring() {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const [ring, setRing] = useState({ running: false, steps: [], error: null });

  const [live, setLive] = useState(null);
  const [liveError, setLiveError] = useState(null);
  const [openRow, setOpenRow] = useState(null);

  const loadLive = useCallback(async () => {
    try {
      setLive(await getLive());
      setLiveError(null);
    } catch (e) {
      setLiveError(e.message);
    }
  }, []);

  // Load once, then refresh every 8 seconds so the feed stays current.
  useEffect(() => {
    loadLive();
    const timer = setInterval(loadLive, 8000);
    return () => clearInterval(timer);
  }, [loadLive]);

  const update = (field) => (event) => setForm({ ...form, [field]: event.target.value });

  async function handleSubmit(event) {
    event.preventDefault();
    setError(null);

    const payload = {
      user_id: form.user_id.trim(),
      device_id: form.device_id.trim(),
      ip_id: form.ip_id.trim(),
      merchant_id: form.merchant_id.trim(),
      amount: Number(form.amount),
    };

    if (!payload.user_id || !payload.device_id || !payload.ip_id || !payload.merchant_id) {
      setError("User ID, device ID, IP and merchant ID are all required.");
      return;
    }
    if (!(payload.amount > 0)) {
      setError("Amount must be greater than 0.");
      return;
    }

    setSubmitting(true);
    try {
      setResult(await scoreTransaction(payload));
      loadLive();
    } catch (e) {
      setError(e.message);
    } finally {
      setSubmitting(false);
    }
  }

  // Sends 6 transactions that share one device + IP but come from 6 different
  // accounts. A fresh random tag makes every run a brand-new ring.
  async function runRingDemo() {
    const tag = Math.random().toString(16).slice(2, 6);
    setRing({ running: true, steps: [], error: null });
    setError(null);

    try {
      for (let n = 1; n <= 6; n += 1) {
        const user = `ring_user_${String(n).padStart(2, "0")}_${tag}`;
        const response = await scoreTransaction({
          user_id: user,
          device_id: `ring_device_${tag}`,
          ip_id: `ring_ip_${tag}`,
          merchant_id: "merchant_demo",
          amount: 900,
        });
        setResult(response);
        setRing((prev) => ({
          ...prev,
          steps: [...prev.steps, { n, user, risk: response.risk_score, action: response.action }],
        }));
        await sleep(500);
      }
    } catch (e) {
      setRing((prev) => ({ ...prev, error: e.message }));
    }

    setRing((prev) => ({ ...prev, running: false }));
    loadLive();
  }

  return (
    <div className="page">
      <div className="grid-2">
        {/* ---------- Score a transaction ---------- */}
        <Card
          title="Score a transaction"
          subtitle="Enter the details of one transaction to get an advisory decision."
        >
          <form onSubmit={handleSubmit} className="form" noValidate>
            <div className="form-grid">
              <label>
                User ID
                <input value={form.user_id} onChange={update("user_id")} />
              </label>
              <label>
                Merchant ID
                <input value={form.merchant_id} onChange={update("merchant_id")} />
              </label>
              <label>
                Device ID
                <input value={form.device_id} onChange={update("device_id")} />
              </label>
              <label>
                Amount (₹)
                <input type="number" min="1" step="any" value={form.amount} onChange={update("amount")} />
              </label>
              <label>
                IP address / ID
                <input value={form.ip_id} onChange={update("ip_id")} />
              </label>
            </div>

            {error && <div className="form-error">{error}</div>}

            <div className="form-actions">
              <button type="submit" className="btn btn-primary" disabled={submitting || ring.running}>
                {submitting ? "Scoring..." : "Score transaction"}
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  setForm(DEFAULT_FORM);
                  setError(null);
                }}
              >
                Reset
              </button>
            </div>
          </form>
        </Card>

        {/* ---------- Result ---------- */}
        <Card title="Decision" subtitle="Latest scored transaction">
          {!result ? (
            <Empty>Score a transaction or run the fraud-ring demo to see a decision here.</Empty>
          ) : (
            <div className="result">
              <div className="result-top">
                <div>
                  <div className="result-score">{fmtScore(result.risk_score)}</div>
                  <div className="result-caption">final risk score</div>
                </div>
                <Badge action={result.action} />
              </div>

              <Gauge score={result.risk_score} />

              <div className="breakdown">
                <div className="breakdown-item">
                  <span>ML model</span>
                  <strong>{fmtScore(result.model_score)}</strong>
                  <em>60% weight</em>
                </div>
                <div className="breakdown-item">
                  <span>Graph / identity</span>
                  <strong>{fmtScore(result.graph_score)}</strong>
                  <em>25% weight</em>
                </div>
                <div className="breakdown-item">
                  <span>Rules</span>
                  <strong>{fmtScore(result.rule_score)}</strong>
                  <em>15% weight</em>
                </div>
              </div>

              <h3 className="small-title">Why this decision</h3>
              <ul className="evidence">
                {result.evidence.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
              <p className="muted tiny">Advisory only: nothing is blocked automatically.</p>
            </div>
          )}
        </Card>
      </div>

      {/* ---------- Fraud-ring simulation ---------- */}
      <Card
        title="Fraud-ring simulation"
        subtitle="Six different accounts transact from the same device and IP. Watch the risk escalate."
        right={
          <button className="btn btn-accent" onClick={runRingDemo} disabled={ring.running || submitting}>
            {ring.running ? "Running..." : "Run fraud-ring demo"}
          </button>
        }
      >
        {ring.error && <ErrorBox message={ring.error} />}
        {ring.steps.length === 0 && !ring.running ? (
          <Empty>
            Click “Run fraud-ring demo”. It sends 6 transactions (₹900 each) with 6 different users but one
            shared device and IP, using fresh IDs each time so every run is a new ring.
          </Empty>
        ) : (
          <div className="grid-2 ring">
            <div>
              <table className="table table-compact">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>User</th>
                    <th>Risk</th>
                    <th>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {ring.steps.map((step) => (
                    <tr key={step.n}>
                      <td>{step.n}</td>
                      <td className="mono">{step.user}</td>
                      <td>
                        <RiskBar score={step.risk} />
                      </td>
                      <td>
                        <Badge action={step.action} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <EscalationChart steps={ring.steps} />
          </div>
        )}
      </Card>

      {/* ---------- Live feed ---------- */}
      <div className="section-head">
        <h2>Live scored transactions</h2>
        <button className="btn btn-ghost btn-sm" onClick={loadLive}>
          Refresh
        </button>
      </div>

      {liveError && <ErrorBox message={liveError} onRetry={loadLive} />}

      {!live && !liveError && <Spinner text="Loading live transactions..." />}

      {live && live.metrics.total === 0 && (
        <Card>
          <Empty>No live transactions yet. Score one above and it will appear here.</Empty>
        </Card>
      )}

      {live && live.metrics.total > 0 && (
        <>
          <div className="metrics">
            <Metric label="Live transactions" value={live.metrics.total} />
            <Metric label="Review queue" value={live.metrics.review} color="#d97706" />
            <Metric label="Step-up queue" value={live.metrics.step_up} color="#dc2626" />
            <Metric label="Average risk" value={fmtScore(live.metrics.avg_risk)} />
          </div>

          <div className="grid-2">
            <Card title="Risk-score distribution">
              <RiskHistogram data={live.histogram} />
            </Card>
            <Card title="Advisory decisions">
              <DecisionDonut data={live.decisions} />
            </Card>
          </div>

          <Card title="Most recent decisions" subtitle="Click a row to see the evidence.">
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Transaction</th>
                    <th>User</th>
                    <th>Device</th>
                    <th>IP</th>
                    <th className="right">Amount</th>
                    <th>Risk</th>
                    <th>Decision</th>
                  </tr>
                </thead>
                <tbody>
                  {live.rows.map((row) => (
                    <FeedRow
                      key={row.transaction_id}
                      row={row}
                      open={openRow === row.transaction_id}
                      onToggle={() => setOpenRow(openRow === row.transaction_id ? null : row.transaction_id)}
                    />
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}

function FeedRow({ row, open, onToggle }) {
  return (
    <>
      <tr className="clickable" onClick={onToggle}>
        <td className="nowrap">{fmtTime(row.timestamp)}</td>
        <td className="mono">{row.transaction_id}</td>
        <td className="mono">{row.user_id}</td>
        <td className="mono">{row.device_id}</td>
        <td className="mono">{row.ip_id}</td>
        <td className="right nowrap">{fmtMoney(row.amount)}</td>
        <td>
          <RiskBar score={row.risk_score} />
        </td>
        <td>
          <Badge action={row.action} />
        </td>
      </tr>
      {open && (
        <tr className="detail-row">
          <td colSpan={8}>
            <ul className="evidence">
              {row.evidence.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          </td>
        </tr>
      )}
    </>
  );
}
