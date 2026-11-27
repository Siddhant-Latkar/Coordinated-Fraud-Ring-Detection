"""
The single scoring pipeline: entity stats -> features -> model + rules
-> final advisory decision -> persisted record.

app/api.py's /transactions endpoint and app/dashboard.py's live
transaction form both call score_transaction() directly, so there is
exactly one place that combines the model score, graph score, and rule
score into a final decision -- never a second, hand-rolled copy that
could quietly drift out of sync.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from src.database import (
    get_entity_stats,
    get_transaction_by_id,
    insert_transaction,
    parse_iso,
    to_iso,
)
from src.decisioning import choose_action, combine_scores
from src.realtime_features import build_realtime_features
from src.rules import evaluate_rules

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "risk_model.joblib"

_MODEL_CACHE = {"mtime": None, "bundle": None}


class ModelNotTrainedError(RuntimeError):
    pass


class InvalidTransactionError(ValueError):
    """
    Raised for a payload that can't be scored safely -- e.g. a
    non-positive amount. This matters beyond input hygiene: a
    negative/zero amount produces amount_log = log1p(negative) = NaN,
    and the model was observed to silently return a low, seemingly
    valid score for that NaN input rather than erroring. That's a real
    gap an attacker could exploit deliberately (submit a nonsensical
    amount specifically to force a low risk score), so this is
    rejected up front rather than left to "the model probably handles
    it".
    """
    pass


def get_model_bundle():
    """
    Returns the trained model, cached in memory. The cache is keyed on the model file's
    modification time, so retraining (python -m src.train) is picked up by a RUNNING
    server on the next request -- no restart needed.
    """
    if not MODEL_PATH.exists():
        raise ModelNotTrainedError("Model not found. Run: python -m src.train")

    mtime = MODEL_PATH.stat().st_mtime_ns
    if _MODEL_CACHE["mtime"] != mtime:
        _MODEL_CACHE["bundle"] = joblib.load(MODEL_PATH)
        _MODEL_CACHE["mtime"] = mtime
    return _MODEL_CACHE["bundle"]


def _record_to_response(record: dict) -> dict:
    evidence = record["evidence"]
    if isinstance(evidence, str):
        evidence = json.loads(evidence)

    return {
        "transaction_id": record["transaction_id"],
        "timestamp": record["timestamp"],
        "risk_score": round(record["final_risk_score"], 4),
        "model_score": record["model_score"],
        "graph_score": record["graph_score"],
        "rule_score": record["rule_score"],
        "action": record["action"],
        "evidence": evidence,
        "entity_stats_24h": None,
        "advisory": True,
        "duplicate": True,
    }


def score_transaction(payload: dict) -> dict:
    """
    payload must contain: user_id, device_id, ip_id, merchant_id,
    amount, and optionally transaction_id / timestamp.

    Returns the same response shape the /transactions endpoint returns,
    and persists the scored transaction to the database.

    Re-scoring an already-seen transaction_id is idempotent: it returns
    the originally stored decision instead of raising, rather than
    crashing on a duplicate-primary-key error.
    """
    payload = dict(payload)  # never mutate the caller's dict

    amount = payload.get("amount")
    if amount is None or not np.isfinite(amount) or amount <= 0:
        raise InvalidTransactionError(
            f"amount must be a finite positive number, got: {amount!r}"
        )

    # Whitespace-only IDs are not real identities. Reject them here (not
    # only at the HTTP layer) so every entry point is protected, and trim
    # the rest so " user1 " and "user1" can never become two people.
    for field in ("user_id", "device_id", "ip_id", "merchant_id"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            raise InvalidTransactionError(f"{field} must be a non-empty string")
        payload[field] = value.strip()

    if not payload.get("transaction_id"):
        payload["transaction_id"] = f"tx_live_{uuid.uuid4().hex[:12]}"

    existing = get_transaction_by_id(payload["transaction_id"])
    if existing is not None:
        return _record_to_response(existing)

    timestamp = payload.get("timestamp")
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    elif isinstance(timestamp, str):
        try:
            timestamp = parse_iso(timestamp)
        except ValueError:
            raise InvalidTransactionError(
                f"timestamp is not a valid ISO-8601 datetime: {timestamp!r}"
            )
    # Always stored as UTC, whatever offset the caller used.
    payload["timestamp"] = to_iso(timestamp)

    stats = get_entity_stats(
        user_id=payload["user_id"],
        device_id=payload["device_id"],
        ip_id=payload["ip_id"],
        merchant_id=payload["merchant_id"],
        timestamp=payload["timestamp"],
    )

    model_bundle = get_model_bundle()
    model = model_bundle["model"]
    model_features = model_bundle["features"]

    live_features = build_realtime_features(payload, stats)

    model_score = float(model.predict_proba(live_features[model_features])[0, 1])
    graph_score = float(live_features["graph_risk_score"].iloc[0])
    rule_score, evidence = evaluate_rules(payload, stats)

    final_risk_score = combine_scores(model_score, graph_score, rule_score, stats["device_unique_users_30d"])
    action = choose_action(final_risk_score)

    evidence = list(evidence)
    evidence.insert(0, f"ML model score: {model_score:.4f}")
    evidence.insert(1, f"Graph relationship score: {graph_score:.4f}")
    evidence.insert(2, f"Rule score: {rule_score:.4f}")

    record = {
        **payload,
        "model_score": model_score,
        "graph_score": graph_score,
        "rule_score": rule_score,
        "final_risk_score": final_risk_score,
        "action": action,
        "evidence": json.dumps(evidence),
    }

    try:
        insert_transaction(record)
    except Exception as error:
        # Race: two callers scored the same brand-new transaction_id at
        # the same time. Whoever loses the race just returns the
        # winner's already-persisted result instead of failing.
        existing = get_transaction_by_id(payload["transaction_id"])
        if existing is not None:
            return _record_to_response(existing)
        raise

    return {
        "transaction_id": payload["transaction_id"],
        "timestamp": payload["timestamp"],
        "risk_score": round(final_risk_score, 4),
        "model_score": model_score,
        "graph_score": graph_score,
        "rule_score": rule_score,
        "action": action,
        "evidence": evidence,
        "entity_stats_24h": stats,
        "advisory": True,
        "duplicate": False,
    }
