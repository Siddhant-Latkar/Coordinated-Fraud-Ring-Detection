import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ACTION_META } from "./common";

// Stacked histogram of risk scores, split by decision.
export function RiskHistogram({ data }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
        <XAxis dataKey="bin" tick={{ fontSize: 11, fill: "#6b7280" }} interval={1} />
        <YAxis tick={{ fontSize: 11, fill: "#6b7280" }} allowDecimals={false} />
        <Tooltip cursor={{ fill: "rgba(79,70,229,0.06)" }} labelFormatter={(v) => `Risk from ${v}`} />
        <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="allow" name="Allow" stackId="a" fill={ACTION_META.allow.color} />
        <Bar dataKey="review" name="Review" stackId="a" fill={ACTION_META.review.color} />
        <Bar dataKey="step_up" name="Step-up" stackId="a" fill={ACTION_META.step_up.color} />
      </BarChart>
    </ResponsiveContainer>
  );
}

// Donut of how many transactions got each decision.
export function DecisionDonut({ data }) {
  const rows = data.filter((d) => d.count > 0);
  const total = data.reduce((sum, d) => sum + d.count, 0);

  if (total === 0) {
    return <div className="empty">No data to chart.</div>;
  }

  return (
    <ResponsiveContainer width="100%" height={260}>
      <PieChart>
        <Pie
          data={rows}
          dataKey="count"
          nameKey="action"
          innerRadius={62}
          outerRadius={92}
          paddingAngle={2}
          stroke="none"
        >
          {rows.map((row) => (
            <Cell key={row.action} fill={ACTION_META[row.action].color} />
          ))}
        </Pie>
        <Tooltip formatter={(value, name) => [value, ACTION_META[name]?.label || name]} />
        <Legend iconType="circle" formatter={(value) => ACTION_META[value]?.label || value} wrapperStyle={{ fontSize: 12 }} />
      </PieChart>
    </ResponsiveContainer>
  );
}

// Line chart for the fraud-ring demo: risk climbing as more accounts share a device.
export function EscalationChart({ steps }) {
  const data = steps.map((s) => ({ name: `#${s.n}`, risk: s.risk }));
  return (
    <ResponsiveContainer width="100%" height={210}>
      <LineChart data={data} margin={{ top: 10, right: 16, left: -16, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
        <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#6b7280" }} />
        <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#6b7280" }} />
        <Tooltip formatter={(v) => [Number(v).toFixed(4), "Risk score"]} />
        <ReferenceLine y={0.5} stroke={ACTION_META.review.color} strokeDasharray="4 4" />
        <ReferenceLine y={0.8} stroke={ACTION_META.step_up.color} strokeDasharray="4 4" />
        <Line
          type="monotone"
          dataKey="risk"
          stroke="#4f46e5"
          strokeWidth={3}
          dot={{ r: 5, fill: "#4f46e5" }}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
