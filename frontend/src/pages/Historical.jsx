import { useEffect, useRef, useState } from "react";
import { getHistory, getHistoryDetail, getSuspicious } from "../api";
import { ACTION_META, Badge, Card, Chip, Empty, ErrorBox, Metric, RiskBar, Spinner } from "../components/common";
import { DecisionDonut, RiskHistogram } from "../components/charts";
import { fmtMoney, fmtNum, fmtScore, fmtTime } from "../format";

const ACTIONS = ["allow", "review", "step_up"];
const LABELS = [
  { value: 0, text: "Normal" },
  { value: 1, text: "Synthetic fraud" },
];

const toggle = (list, item) => (list.includes(item) ? list.filter((x) => x !== item) : [...list, item]);

export default function Historical() {
  const [actions, setActions] = useState(ACTIONS);
  const [labels, setLabels] = useState([0, 1]);

  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [refreshing, setRefreshing] = useState(false);

  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailError, setDetailError] = useState(null);

  const [suspicious, setSuspicious] = useState(null);

  // Used to ignore an old response if the filters changed while it was loading.
  const latest = useRef(0);

  useEffect(() => {
    const request = ++latest.current;
    setRefreshing(true);

    getHistory(actions, labels)
      .then((response) => {
        if (request !== latest.current) return;
        setData(response);
        setError(null);
      })
      .catch((e) => {
        if (request === latest.current) setError(e.message);
      })
      .finally(() => {
        if (request === latest.current) setRefreshing(false);
      });
  }, [actions, labels]);

  useEffect(() => {
    getSuspicious()
      .then(setSuspicious)
      .catch(() => setSuspicious({ devices: [], ips: [] }));
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    setDetail(null);
    setDetailError(null);
    getHistoryDetail(selectedId)
      .then(setDetail)
      .catch((e) => setDetailError(e.message));
  }, [selectedId]);

  if (error && !data) {
    return (
      <div className="page">
        <ErrorBox message={error} />
      </div>
    );
  }

  if (!data) {
    return (
      <div className="page">
        <Spinner text="Scoring 10,000 historical transactions (a few seconds the first time)..." />
      </div>
    );
  }

  return (
    <div className="page">
      <Card
        title="Filters"
        subtitle="Apply to the metrics, charts and explorer below. The shared-entity scan always covers the full dataset."
        right={refreshing ? <span className="muted tiny">Updating...</span> : null}
      >
        <div className="filters">
          <div className="filter-group">
            <span className="filter-label">Decision</span>
            {ACTIONS.map((action) => (
              <Chip
                key={action}
                active={actions.includes(action)}
                color={ACTION_META[action].color}
                onClick={() => setActions(toggle(actions, action))}
              >
                {ACTION_META[action].label}
              </Chip>
            ))}
          </div>
          <div className="filter-group">
            <span className="filter-label">Actual label</span>
            {LABELS.map((label) => (
              <Chip
                key={label.value}
                active={labels.includes(label.value)}
                onClick={() => setLabels(toggle(labels, label.value))}
              >
                {label.text}
              </Chip>
            ))}
          </div>
        </div>
      </Card>

      <div className="metrics">
        <Metric label="Transactions" value={fmtNum(data.metrics.total)} />
        <Metric label="Synthetic fraud" value={fmtNum(data.metrics.fraud)} />
        <Metric label="Reviews" value={fmtNum(data.metrics.review)} color="#d97706" />
        <Metric label="Step-up" value={fmtNum(data.metrics.step_up)} color="#dc2626" />
      </div>

      {data.metrics.total === 0 ? (
        <Card>
          <Empty>No historical transactions match the selected filters.</Empty>
        </Card>
      ) : (
        <>
          <div className="grid-2">
            <Card title="Risk-score distribution" subtitle="Blended score: model + graph + rules">
              <RiskHistogram data={data.histogram} />
            </Card>
            <Card title="Decision distribution">
              <DecisionDonut data={data.decisions} />
            </Card>
          </div>

          <div className="grid-explorer">
            <Card
              title="Transaction explorer"
              subtitle={`Top ${data.rows.length} by risk score. Click a row to investigate.`}
            >
              <div className="table-wrap tall">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Transaction</th>
                      <th>Device</th>
                      <th className="right">Amount</th>
                      <th>Risk</th>
                      <th>Decision</th>
                      <th>Actual</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.rows.map((row) => (
                      <tr
                        key={row.transaction_id}
                        className={`clickable ${selectedId === row.transaction_id ? "selected" : ""}`}
                        onClick={() => setSelectedId(row.transaction_id)}
                      >
                        <td className="mono">{row.transaction_id}</td>
                        <td className="mono">{row.device_id}</td>
                        <td className="right nowrap">{fmtMoney(row.amount)}</td>
                        <td>
                          <RiskBar score={row.risk_score} />
                        </td>
                        <td>
                          <Badge action={row.action} />
                        </td>
                        <td>
                          <span className={`tag ${row.label === 1 ? "tag-fraud" : ""}`}>
                            {row.label === 1 ? "Fraud" : "Normal"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card title="Investigation" className="sticky">
              {!selectedId && <Empty>Select a transaction to see its evidence and related activity.</Empty>}
              {selectedId && detailError && <ErrorBox message={detailError} />}
              {selectedId && !detail && !detailError && <Spinner text="Loading..." />}
              {detail && <Detail detail={detail} />}
            </Card>
          </div>
        </>
      )}

      <div className="section-head">
        <h2>Most suspicious shared entities</h2>
        <span className="muted tiny">Full dataset, independent of the filters</span>
      </div>

      {!suspicious ? (
        <Spinner text="Scanning for shared devices and IPs..." />
      ) : (
        <div className="grid-2">
          <EntityTable title="Devices shared by multiple users" rows={suspicious.devices} />
          <EntityTable title="IP addresses shared by multiple users" rows={suspicious.ips} />
        </div>
      )}
    </div>
  );
}

function Detail({ detail }) {
  return (
    <div className="detail">
      <div className="detail-head">
        <div>
          <div className="mono strong">{detail.transaction_id}</div>
          <div className="muted tiny">
            {fmtTime(detail.timestamp)} · {fmtMoney(detail.amount)}
          </div>
        </div>
        <Badge action={detail.action} />
      </div>

      <div className="mini-metrics">
        <div>
          <span>Model</span>
          <strong>{fmtScore(detail.model_score)}</strong>
        </div>
        <div>
          <span>Graph</span>
          <strong>{fmtScore(detail.graph_score)}</strong>
        </div>
        <div>
          <span>Rules</span>
          <strong>{fmtScore(detail.rule_score)}</strong>
        </div>
        <div>
          <span>Blended</span>
          <strong>{fmtScore(detail.risk_score)}</strong>
        </div>
      </div>

      <p className="tiny muted">
        Actual label:{" "}
        <span className={`tag ${detail.label === 1 ? "tag-fraud" : ""}`}>
          {detail.label === 1 ? "Synthetic fraud" : "Normal"}
        </span>
      </p>

      <h3 className="small-title">Risk evidence</h3>
      <ul className="evidence">
        {detail.evidence.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>

      <h3 className="small-title">Related activity ({detail.timeline.length})</h3>
      <div className="table-wrap short">
        <table className="table table-compact">
          <thead>
            <tr>
              <th>Time</th>
              <th>User</th>
              <th>Risk</th>
            </tr>
          </thead>
          <tbody>
            {detail.timeline.map((row) => (
              <tr key={row.transaction_id} className={row.transaction_id === detail.transaction_id ? "selected" : ""}>
                <td className="nowrap">{fmtTime(row.timestamp)}</td>
                <td className="mono">{row.user_id}</td>
                <td>
                  <RiskBar score={row.risk_score} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function EntityTable({ title, rows }) {
  return (
    <Card title={title}>
      {rows.length === 0 ? (
        <Empty>None found.</Empty>
      ) : (
        <div className="table-wrap">
          <table className="table table-compact">
            <thead>
              <tr>
                <th>ID</th>
                <th className="right">Txns</th>
                <th className="right">Users</th>
                <th>Max risk</th>
                <th className="right">Fraud rows</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id}>
                  <td className="mono">{row.id}</td>
                  <td className="right">{row.transactions}</td>
                  <td className="right">{row.users}</td>
                  <td>
                    <RiskBar score={row.max_risk} />
                  </td>
                  <td className="right">{row.fraud_labels}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
