import { useEffect, useState } from "react";
import { getModelMetrics } from "../api";
import { ACTION_META, Card, ErrorBox, Metric, Spinner } from "../components/common";
import { fmtDate, fmtMoney, fmtNum, fmtPct } from "../format";

export default function ModelPerformance() {
  const [m, setM] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getModelMetrics()
      .then(setM)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="page">
        <ErrorBox message={error} />
      </div>
    );
  }

  if (!m) {
    return (
      <div className="page">
        <Spinner text="Evaluating the model on the held-out test set..." />
      </div>
    );
  }

  const c = m.confusion;
  const b = m.blend;

  return (
    <div className="page">
      <div className="notice">
        <strong>Held-out evaluation.</strong> The model was trained on the first {fmtNum(m.train_size)} transactions
        and tested on the last {fmtNum(m.test_size)} (a chronological split, never shuffled), of which{" "}
        {m.test_fraud} are fraud. Features only ever use information from <em>before</em> each transaction.
      </div>

      <div className="metrics">
        <Metric label="PR-AUC" value={m.pr_auc.toFixed(3)} hint="Area under precision-recall curve" />
        <Metric label="Precision" value={m.precision.toFixed(3)} hint="Of flagged, how many were fraud" />
        <Metric label="Recall" value={m.recall.toFixed(3)} hint="Of all fraud, how many were caught" />
        <Metric label="False positives" value={c.fp} hint={`out of ${fmtNum(c.fp + c.tn)} legitimate`} color="#d97706" />
      </div>

      <div className="grid-2">
        <Card title="Confusion matrix" subtitle={`Decision threshold ${m.threshold} on the model score`}>
          <div className="confusion">
            <div className="cm-corner" />
            <div className="cm-head">Predicted fraud</div>
            <div className="cm-head">Predicted normal</div>

            <div className="cm-side">Actually fraud</div>
            <div className="cm-cell cm-good">
              <strong>{c.tp}</strong>
              <span>True positives</span>
            </div>
            <div className="cm-cell cm-bad">
              <strong>{c.fn}</strong>
              <span>Missed fraud</span>
            </div>

            <div className="cm-side">Actually normal</div>
            <div className="cm-cell cm-warn">
              <strong>{c.fp}</strong>
              <span>False alarms</span>
            </div>
            <div className="cm-cell cm-good">
              <strong>{fmtNum(c.tn)}</strong>
              <span>True negatives</span>
            </div>
          </div>
        </Card>

        <Card
          title="Business impact"
          subtitle={`Includes false-positive cost: each wrongly flagged customer costs ${fmtMoney(m.review_cost_per_fp)} to review.`}
        >
          <div className="impact">
            <div className="impact-row">
              <span>Fraud caught ({c.tp} × avg {fmtMoney(m.avg_fraud_amount)})</span>
              <strong className="good">{fmtMoney(m.fraud_caught)}</strong>
            </div>
            <div className="impact-row">
              <span>Review cost ({c.fp} false alarms)</span>
              <strong className="warn">− {fmtMoney(m.review_cost)}</strong>
            </div>
            <div className="impact-row impact-total">
              <span>Net estimated value</span>
              <strong>{fmtMoney(m.net_value)}</strong>
            </div>
          </div>
          <p className="muted tiny">
            The review cost is a placeholder assumption; replace it with a real operations cost once available.
          </p>
        </Card>
      </div>

      <div className="grid-2">
        <Card title="How a decision is made" subtitle="Three signals are blended into one risk score.">
          <div className="blend">
            <div className="blend-bar">
              <div style={{ width: `${b.model * 100}%`, background: "#4f46e5" }}>ML model {fmtPct(b.model, 0)}</div>
              <div style={{ width: `${b.graph * 100}%`, background: "#0ea5e9" }}>Graph {fmtPct(b.graph, 0)}</div>
              <div style={{ width: `${b.rules * 100}%`, background: "#64748b" }}>Rules {fmtPct(b.rules, 0)}</div>
            </div>
            <div className="thresholds">
              <div>
                <span className="dot" style={{ background: ACTION_META.allow.color }} />
                Below {b.review_threshold}: <strong>Allow</strong>
              </div>
              <div>
                <span className="dot" style={{ background: ACTION_META.review.color }} />
                {b.review_threshold} to {b.step_up_threshold}: <strong>Review</strong>
              </div>
              <div>
                <span className="dot" style={{ background: ACTION_META.step_up.color }} />
                {b.step_up_threshold} and above: <strong>Step-up verification</strong>
              </div>
            </div>
          </div>
        </Card>

        <Card title="Dataset" subtitle="Synthetic: fraud typologies plus benign shared devices and IPs.">
          <div className="facts">
            <div>
              <span>Transactions</span>
              <strong>{fmtNum(m.dataset.transactions)}</strong>
            </div>
            <div>
              <span>Fraud rate</span>
              <strong>{fmtPct(m.dataset.fraud_rate, 2)}</strong>
            </div>
            <div>
              <span>Users</span>
              <strong>{fmtNum(m.dataset.users)}</strong>
            </div>
            <div>
              <span>Devices</span>
              <strong>{fmtNum(m.dataset.devices)}</strong>
            </div>
            <div>
              <span>IP addresses</span>
              <strong>{fmtNum(m.dataset.ips)}</strong>
            </div>
            <div>
              <span>Merchants</span>
              <strong>{fmtNum(m.dataset.merchants)}</strong>
            </div>
          </div>
          <p className="muted tiny">
            {fmtDate(m.dataset.start)} to {fmtDate(m.dataset.end)} · {m.dataset.fraud} fraud rows
          </p>
        </Card>
      </div>

      <Card title={`The ${m.features.length} model features`} subtitle="Every feature uses only transactions that happened before the one being scored.">
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Group</th>
                <th>What it measures</th>
              </tr>
            </thead>
            <tbody>
              {m.features.map((f) => (
                <tr key={f.name}>
                  <td className="mono">{f.name}</td>
                  <td>
                    <span className="tag">{f.group}</span>
                  </td>
                  <td>{f.description}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="notice notice-warn">
        <strong>Read these numbers honestly.</strong> They come from synthetic data: device-and-IP rings, device-only and
        IP-only rings, partial evasion and single-account bursts, mixed with benign couples, families, offices, cafes and
        dorms. Real fraud will be messier. Roughly 3 in 10 fraud rows are the first members of a ring, which have no
        history yet and cannot be flagged by any history-based detector, so recall is lower than for fraud that shows
        evidence. Weights, thresholds and the review cost are placeholders to tune on real data.
      </div>
    </div>
  );
}
