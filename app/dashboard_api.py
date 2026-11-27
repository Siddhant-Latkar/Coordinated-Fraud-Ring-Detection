"""
Read-only endpoints that feed the React dashboard (frontend/).

This file adds NO new scoring or decision logic. Every number here comes
from code that already exists and is unchanged:

  - src.features.build_features        -> the leak-free training features
  - src.rules.evaluate_rules           -> the rule score + plain-English evidence
  - src.decisioning                    -> blend weights + allow/review/step_up
  - models/risk_model.joblib           -> the trained model
  - src.train constants                -> decision threshold + review cost

The historical view computes exactly what the old Streamlit dashboard
computed, so the React UI and the old UI show identical numbers.

Heavy work (building features for all 10,000 rows) is done lazily on the
first request and cached, so importing this module stays instant and the
existing tests are unaffected.
"""

import json
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)

from src.database import get_recent_transactions
from src.decisioning import (
    GRAPH_WEIGHT,
    MODEL_WEIGHT,
    REVIEW_THRESHOLD,
    RULE_WEIGHT,
    STEP_UP_THRESHOLD,
    choose_action,
    combine_scores,
)
from src.features import STAT_KEYS, build_features
from src.rules import evaluate_rules
from src.scoring import MODEL_PATH
from src.train import DECISION_THRESHOLD, REVIEW_COST_PER_FALSE_POSITIVE

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "transactions.csv"

router = APIRouter(prefix="/api")

ACTIONS = ["allow", "review", "step_up"]

NO_SIGNAL_TEXT = "No high-confidence rule signal detected"

FEATURE_INFO = {
    "amount_log": ("Amount", "Log-scaled transaction amount."),
    "user_txn_count_1h": ("Velocity", "Prior transactions by this account in the last hour."),
    "user_txn_count_24h": ("Velocity", "Prior transactions by this account in the last 24 hours."),
    "device_txn_count_1h": ("Velocity", "Prior transactions from this device in the last hour."),
    "device_txn_count_24h": ("Velocity", "Prior transactions from this device in the last 24 hours."),
    "ip_txn_count_1h": ("Velocity", "Prior transactions from this IP in the last hour."),
    "ip_txn_count_24h": ("Velocity", "Prior transactions from this IP in the last 24 hours."),
    "merchant_txn_count_24h": ("Velocity", "Prior transactions at this merchant in the last 24 hours."),
    "device_unique_users_1h": ("Device sharing", "Distinct accounts that used this device in the last hour."),
    "device_unique_users_24h": ("Device sharing", "Distinct accounts that used this device in the last 24 hours."),
    "device_unique_users_30d": ("Device sharing", "Distinct accounts that used this device in the last 30 days."),
    "ip_unique_users_1h": ("IP sharing", "Distinct accounts that used this IP in the last hour."),
    "ip_unique_users_24h": ("IP sharing", "Distinct accounts that used this IP in the last 24 hours."),
    "ip_unique_users_30d": ("IP sharing", "Distinct accounts that used this IP in the last 30 days."),
    "device_unique_ips_30d": ("Diversity", "Distinct IPs this device has used in 30 days (network hopping)."),
    "ip_unique_devices_30d": ("Diversity", "Distinct devices seen on this IP in 30 days (office vs. ring)."),
    "graph_risk_score": ("Graph signal", "Combined 30-day device + IP sharing, capped at 1.0."),
}


# ---------------------------------------------------------------------------
# Historical data (cached, computed once)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _historical_for(model_mtime_ns: int) -> pd.DataFrame:
    """
    Model score + graph score + rule score + blended risk + action for
    every historical row. Same logic the Streamlit dashboard used.
    """
    bundle = joblib.load(MODEL_PATH)
    raw = pd.read_csv(DATA_PATH)

    built = build_features(raw)
    built["model_score"] = bundle["model"].predict_proba(built[bundle["features"]])[:, 1]

    rule_scores = []
    rule_evidence = []
    stat_cols = list(STAT_KEYS)
    for row in built[stat_cols + ["amount"]].to_dict("records"):
        # Counts are whole numbers; int() keeps the evidence text clean ("2" not "2.0").
        score, evidence = evaluate_rules({"amount": row["amount"]}, {k: int(row[k]) for k in stat_cols})
        rule_scores.append(score)
        rule_evidence.append(json.dumps(evidence))

    built["rule_score"] = rule_scores
    built["rule_evidence"] = rule_evidence

    built["risk_score"] = combine_scores(
        built["model_score"].to_numpy(), built["graph_risk_score"].to_numpy(),
        built["rule_score"].to_numpy(), built["device_unique_users_30d"].to_numpy(),
    )
    built["action"] = built["risk_score"].apply(choose_action)

    return built


_LOCK = threading.Lock()


def _historical() -> pd.DataFrame:
    """One computation at a time (others wait and reuse it); recomputed if the model file changes."""
    with _LOCK:
        return _historical_for(MODEL_PATH.stat().st_mtime_ns)


_historical.cache_clear = _historical_for.cache_clear


def warm_caches():
    """Fill both analytics caches in the background at start-up so the first dashboard visit is instant."""
    try:
        if MODEL_PATH.exists() and DATA_PATH.exists():
            _historical()
            _model_metrics()
    except Exception:
        pass            # warming is best-effort; real requests report real errors


def _history() -> pd.DataFrame:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not found. Run: python -m src.train")
    if not DATA_PATH.exists():
        raise HTTPException(status_code=503, detail="Data not found. Run: python -m src.generate_data")
    return _historical()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _r(value, digits=4):
    return round(float(value), digits)


def _histogram(frame: pd.DataFrame, score_col: str):
    """20 equal bins over 0..1, with a count per action, for a stacked bar chart."""
    edges = np.linspace(0, 1, 21)
    counts = {}
    for action in ACTIONS:
        values = frame.loc[frame["action"] == action, score_col].to_numpy(dtype=float)
        counts[action], _ = np.histogram(values, bins=edges)

    return [
        {
            "bin": f"{edges[i]:.2f}",
            "allow": int(counts["allow"][i]),
            "review": int(counts["review"][i]),
            "step_up": int(counts["step_up"][i]),
        }
        for i in range(20)
    ]


def _decision_counts(frame: pd.DataFrame):
    return [{"action": a, "count": int((frame["action"] == a).sum())} for a in ACTIONS]


def _parse_choices(raw, allowed, cast=str):
    """None -> everything; "" -> nothing; "a,b" -> those that are allowed."""
    if raw is None:
        return list(allowed)
    chosen = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = cast(part)
        except ValueError:
            continue
        if value in allowed:
            chosen.append(value)
    return chosen


def _score_lines(model_score, graph_score, rule_score, rule_evidence):
    """Same evidence layout the live scorer returns (src/scoring.py)."""
    return [
        f"ML model score: {model_score:.4f}",
        f"Graph relationship score: {graph_score:.4f}",
        f"Rule score: {rule_score:.4f}",
        *rule_evidence,
    ]


def _history_row(row):
    return {
        "transaction_id": row["transaction_id"],
        "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
        "user_id": row["user_id"],
        "device_id": row["device_id"],
        "ip_id": row["ip_id"],
        "merchant_id": row["merchant_id"],
        "amount": _r(row["amount"], 2),
        "model_score": _r(row["model_score"]),
        "graph_score": _r(row["graph_risk_score"]),
        "rule_score": _r(row["rule_score"]),
        "risk_score": _r(row["risk_score"]),
        "action": row["action"],
        "label": int(row["label"]),
    }


# ---------------------------------------------------------------------------
# Live transactions (scored through the API / dashboard form, stored in SQLite)
# ---------------------------------------------------------------------------

@router.get("/live")
def live(limit: int = 300):
    limit = max(1, min(limit, 2000))

    try:
        records = get_recent_transactions(limit)
    except sqlite3.Error:
        # No table yet, or an unreadable database file: show an empty feed instead of crashing.
        records = []

    rows = []
    for rec in records:
        try:
            evidence = json.loads(rec["evidence"])
        except (TypeError, ValueError):
            evidence = []
        rows.append({
            "transaction_id": rec["transaction_id"],
            "timestamp": rec["timestamp"],
            "user_id": rec["user_id"],
            "device_id": rec["device_id"],
            "ip_id": rec["ip_id"],
            "merchant_id": rec["merchant_id"],
            "amount": _r(rec["amount"], 2),
            "model_score": _r(rec["model_score"]),
            "graph_score": _r(rec["graph_score"]),
            "rule_score": _r(rec["rule_score"]),
            "risk_score": _r(rec["final_risk_score"]),
            "action": rec["action"],
            "evidence": evidence,
        })

    frame = pd.DataFrame(rows, columns=["risk_score", "action"]) if rows else pd.DataFrame(
        {"risk_score": [], "action": []}
    )

    return {
        "metrics": {
            "total": len(rows),
            "allow": int((frame["action"] == "allow").sum()),
            "review": int((frame["action"] == "review").sum()),
            "step_up": int((frame["action"] == "step_up").sum()),
            "avg_risk": _r(frame["risk_score"].mean()) if rows else 0.0,
        },
        "histogram": _histogram(frame, "risk_score"),
        "decisions": _decision_counts(frame),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Historical analysis
# ---------------------------------------------------------------------------

@router.get("/history")
def history(action: str | None = None, label: str | None = None):
    """
    Filtered view of the 10,000 historical transactions. `action` is a
    comma list of allow/review/step_up, `label` a comma list of 0/1.
    Omit a parameter for "all"; pass an empty string for "none".
    """
    df = _history()

    actions = _parse_choices(action, ACTIONS)
    labels = _parse_choices(label, [0, 1], int)

    filtered = df[df["action"].isin(actions) & df["label"].isin(labels)]

    top = filtered.sort_values("risk_score", ascending=False).head(200)

    return {
        "metrics": {
            "total": int(len(filtered)),
            "fraud": int(filtered["label"].sum()),
            "allow": int((filtered["action"] == "allow").sum()),
            "review": int((filtered["action"] == "review").sum()),
            "step_up": int((filtered["action"] == "step_up").sum()),
        },
        "histogram": _histogram(filtered, "risk_score"),
        "decisions": _decision_counts(filtered),
        "rows": [_history_row(r) for r in top.to_dict("records")],
    }


@router.get("/history/{transaction_id}")
def history_detail(transaction_id: str):
    df = _history()

    match = df[df["transaction_id"] == transaction_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"No transaction found: {transaction_id}")

    row = match.iloc[0].to_dict()
    rule_evidence = [e for e in json.loads(row["rule_evidence"]) if e != NO_SIGNAL_TEXT]
    if not rule_evidence:
        rule_evidence = [NO_SIGNAL_TEXT]

    related = df[
        (df["user_id"] == row["user_id"])
        | (df["device_id"] == row["device_id"])
        | (df["ip_id"] == row["ip_id"])
    ].sort_values("timestamp")

    detail = _history_row(row)
    detail["evidence"] = _score_lines(
        row["model_score"], row["graph_risk_score"], row["rule_score"], rule_evidence
    )
    detail["timeline"] = [_history_row(r) for r in related.tail(100).to_dict("records")]
    return detail


@router.get("/suspicious")
def suspicious():
    """Devices / IPs shared by more than one user, fraud-labelled ones first."""
    df = _history()

    def shared(column):
        grouped = (
            df.groupby(column)
            .agg(
                transactions=("transaction_id", "count"),
                users=("user_id", "nunique"),
                max_risk=("risk_score", "max"),
                fraud_labels=("label", "sum"),
            )
            .query("users > 1")
            .sort_values(["fraud_labels", "max_risk"], ascending=False)
            .head(10)
            .reset_index()
        )
        return [
            {
                "id": r[column],
                "transactions": int(r["transactions"]),
                "users": int(r["users"]),
                "max_risk": _r(r["max_risk"]),
                "fraud_labels": int(r["fraud_labels"]),
            }
            for r in grouped.to_dict("records")
        ]

    return {"devices": shared("device_id"), "ips": shared("ip_id")}


# ---------------------------------------------------------------------------
# Model performance (same held-out evaluation as src/train.py)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _model_metrics_for(model_mtime_ns: int):
    bundle = joblib.load(MODEL_PATH)
    features = bundle["features"]

    df = build_features(pd.read_csv(DATA_PATH))

    # Identical to src/train.py: chronological 80/20 split, last 20% held out.
    cut = int(len(df) * 0.8)
    test = df.iloc[cut:]

    proba = bundle["model"].predict_proba(test[features])[:, 1]
    preds = proba > DECISION_THRESHOLD

    tn, fp, fn, tp = confusion_matrix(test["label"], preds).ravel()
    avg_fraud = float(test.loc[test["label"] == 1, "amount"].mean()) if test["label"].sum() else 0.0
    fraud_caught = float(tp) * avg_fraud
    review_cost = float(fp) * REVIEW_COST_PER_FALSE_POSITIVE

    return {
        "pr_auc": _r(average_precision_score(test["label"], proba)),
        "precision": _r(precision_score(test["label"], preds, zero_division=0)),
        "recall": _r(recall_score(test["label"], preds, zero_division=0)),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "train_size": int(cut),
        "test_size": int(len(test)),
        "test_fraud": int(test["label"].sum()),
        "threshold": DECISION_THRESHOLD,
        "avg_fraud_amount": _r(avg_fraud, 2),
        "fraud_caught": _r(fraud_caught, 2),
        "review_cost": _r(review_cost, 2),
        "review_cost_per_fp": REVIEW_COST_PER_FALSE_POSITIVE,
        "net_value": _r(fraud_caught - review_cost, 2),
        "dataset": {
            "transactions": int(len(df)),
            "fraud": int(df["label"].sum()),
            "fraud_rate": _r(df["label"].mean()),
            "users": int(df["user_id"].nunique()),
            "devices": int(df["device_id"].nunique()),
            "ips": int(df["ip_id"].nunique()),
            "merchants": int(df["merchant_id"].nunique()),
            "start": pd.Timestamp(df["timestamp"].min()).isoformat(),
            "end": pd.Timestamp(df["timestamp"].max()).isoformat(),
        },
        "features": [
            {
                "name": name,
                "group": FEATURE_INFO.get(name, ("", ""))[0],
                "description": FEATURE_INFO.get(name, ("", ""))[1],
            }
            for name in features
        ],
    }


def _model_metrics():
    with _LOCK:
        return _model_metrics_for(MODEL_PATH.stat().st_mtime_ns)


@router.get("/model-metrics")
def model_metrics():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not found. Run: python -m src.train")
    if not DATA_PATH.exists():
        raise HTTPException(status_code=503, detail="Data not found. Run: python -m src.generate_data")

    result = dict(_model_metrics())
    result["blend"] = {
        "model": MODEL_WEIGHT,
        "graph": GRAPH_WEIGHT,
        "rules": RULE_WEIGHT,
        "review_threshold": REVIEW_THRESHOLD,
        "step_up_threshold": STEP_UP_THRESHOLD,
    }
    return result
