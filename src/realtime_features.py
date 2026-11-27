"""
Live-serving feature builder: turns the statistics produced by
src.database.get_entity_stats() into the exact vector the model was trained on.
Both sides read the single list in src/features.py (STAT_SPEC), so there is nothing
to keep in sync by hand.
"""

import numpy as np
import pandas as pd

from src.features import STAT_KEYS, graph_risk_score


def build_realtime_features(transaction: dict, stats: dict) -> pd.DataFrame:
    row = {"amount_log": float(np.log1p(transaction["amount"]))}
    for key in STAT_KEYS:
        row[key] = float(stats[key])
    row["graph_risk_score"] = float(
        graph_risk_score(stats["device_unique_users_30d"], stats["ip_unique_users_30d"])
    )
    # All computed columns are kept (callers read graph_risk_score for evidence);
    # the scorer slices down to the model's own feature list.
    return pd.DataFrame([row])
