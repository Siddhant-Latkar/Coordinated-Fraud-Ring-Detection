// All calls to the FastAPI backend live here, so the pages stay simple.

async function request(path, options) {
  const response = await fetch(path, options);

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") {
        message = body.detail;
      } else if (Array.isArray(body.detail)) {
        // FastAPI validation errors: [{ loc: [...], msg: "..." }]
        message = body.detail
          .map((d) => `${(d.loc || []).slice(1).join(".") || "input"}: ${d.msg}`)
          .join("; ");
      }
    } catch {
      // body wasn't JSON; keep the status text
    }
    throw new Error(message);
  }

  return response.json();
}

export const getHealth = () => request("/health");

export const scoreTransaction = (payload) =>
  request("/transactions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

export const getLive = () => request("/api/live?limit=300");

export const getHistory = (actions, labels) => {
  // An empty list is sent as an empty string, which the API treats as "none".
  const params = new URLSearchParams({
    action: actions.join(","),
    label: labels.join(","),
  });
  return request(`/api/history?${params}`);
};

export const getHistoryDetail = (id) =>
  request(`/api/history/${encodeURIComponent(id)}`);

export const getSuspicious = () => request("/api/suspicious");

export const getModelMetrics = () => request("/api/model-metrics");
