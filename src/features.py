"""
Feature engineering, defined ONCE.

STAT_SPEC lists every history statistic: (name, entity, what to count, window).
  * entity   - whose recent history: the user, device, IP or merchant
  * count    - None = number of transactions; a column = number of DISTINCT values of it
  * window   - "1h" (bursts), "24h" (day), "30d" (slow drips)
Training (pandas, below), the live database lookup (src/database.py) and the live
feature builder (src/realtime_features.py) ALL read this one list, so they cannot drift.

Rule for every statistic: use only transactions strictly BEFORE the one being scored
(transactions with the same timestamp do not see each other), identical offline and live.

Why these statistics:
  1h windows       separate a burst (10 payments in an hour) from a busy day;
  unique users     how many accounts share a device / IP (the ring signal);
  diversity        how many IPs one device roams over, how many devices one IP serves -
                   an office (many devices, one IP) looks different from a device ring.
"""

from collections import deque

import numpy as np
import pandas as pd

WINDOWS = {"1h": pd.Timedelta(hours=1), "24h": pd.Timedelta(hours=24), "30d": pd.Timedelta(days=30)}

STAT_SPEC = [
    ("user_txn_count_1h", "user_id", None, "1h"),
    ("user_txn_count_24h", "user_id", None, "24h"),
    ("device_txn_count_1h", "device_id", None, "1h"),
    ("device_txn_count_24h", "device_id", None, "24h"),
    ("ip_txn_count_1h", "ip_id", None, "1h"),
    ("ip_txn_count_24h", "ip_id", None, "24h"),
    ("merchant_txn_count_24h", "merchant_id", None, "24h"),
    ("device_unique_users_1h", "device_id", "user_id", "1h"),
    ("device_unique_users_24h", "device_id", "user_id", "24h"),
    ("device_unique_users_30d", "device_id", "user_id", "30d"),
    ("ip_unique_users_1h", "ip_id", "user_id", "1h"),
    ("ip_unique_users_24h", "ip_id", "user_id", "24h"),
    ("ip_unique_users_30d", "ip_id", "user_id", "30d"),
    ("device_unique_ips_30d", "device_id", "ip_id", "30d"),
    ("ip_unique_devices_30d", "ip_id", "device_id", "30d"),
]
STAT_KEYS = [spec[0] for spec in STAT_SPEC]
FEATURES = ["amount_log"] + STAT_KEYS + ["graph_risk_score"]

# graph_risk_score: sharing a DEVICE between accounts is the strong signal (6 accounts
# saturate it); sharing an IP is common (homes, offices) so it needs far more accounts.
DEVICE_SHARE_SATURATION = 6.0
IP_SHARE_SATURATION = 20.0


def graph_risk_score(device_users_30d, ip_users_30d):
    """Same function offline (arrays) and live (numbers)."""
    return np.minimum(
        1.0,
        np.asarray(device_users_30d, dtype=float) / DEVICE_SHARE_SATURATION
        + np.asarray(ip_users_30d, dtype=float) / IP_SHARE_SATURATION,
    )


def _window_stat(x: pd.DataFrame, entity_col: str, count_col, window: pd.Timedelta) -> np.ndarray:
    """
    For every row: number of prior transactions (or distinct `count_col` values) by the
    same entity within `window`, using only STRICTLY EARLIER timestamps. Mirrors the SQL
    in src/database.py: timestamp >= t - window AND timestamp < t.
    """
    out = np.zeros(len(x), dtype=float)
    window_ns = window.to_timedelta64()

    for _, group in x.groupby(entity_col, sort=False):
        idx = group.index.to_numpy()
        times = group["timestamp"].to_numpy()
        values = group[count_col].to_numpy() if count_col else None

        live = deque()                  # (time, value) inside the window
        seen: dict = {}                 # value -> occurrences inside the window
        waiting = []                    # rows sharing the current timestamp: not yet visible to each other
        waiting_time = None

        for pos in range(len(idx)):
            t = times[pos]
            if waiting_time is not None and t != waiting_time:
                for item in waiting:
                    live.append(item)
                    if count_col:
                        seen[item[1]] = seen.get(item[1], 0) + 1
                waiting = []
            waiting_time = t

            cutoff = t - window_ns
            while live and live[0][0] < cutoff:
                _, old = live.popleft()
                if count_col:
                    seen[old] -= 1
                    if seen[old] == 0:
                        del seen[old]

            out[idx[pos]] = len(seen) if count_col else len(live)
            waiting.append((t, values[pos] if count_col else None))

    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["timestamp"] = pd.to_datetime(x["timestamp"])
    x = x.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    x["amount_log"] = np.log1p(x["amount"])
    for name, entity, count_col, window in STAT_SPEC:
        x[name] = _window_stat(x, entity, count_col, WINDOWS[window])
    x["graph_risk_score"] = graph_risk_score(x["device_unique_users_30d"], x["ip_unique_users_30d"])
    return x
