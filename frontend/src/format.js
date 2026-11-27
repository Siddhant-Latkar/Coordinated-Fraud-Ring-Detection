export const fmtMoney = (value) =>
  "₹" +
  Number(value).toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

export const fmtScore = (value) => Number(value).toFixed(2);

export const fmtPct = (value, digits = 1) => (Number(value) * 100).toFixed(digits) + "%";

export const fmtNum = (value) => Number(value).toLocaleString("en-IN");

export const fmtTime = (iso) => {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
};

export const fmtDate = (iso) => {
  const date = new Date(iso);
  return date.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
};
