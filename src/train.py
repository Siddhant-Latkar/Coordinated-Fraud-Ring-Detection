"""
Trains the risk model on a chronological (never shuffled) split and prints an HONEST
scorecard: precision, recall, PR-AUC, a confusion matrix and an estimated rupee
cost/benefit (false positives cost real customers' time, so they are priced in).

Paths are anchored to the project folder, so this works from any directory, and the
model file is written atomically so a running server never reads a half-written file.
"""

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

from src.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "transactions.csv"
MODEL_PATH = ROOT / "models" / "risk_model.joblib"

# Placeholder assumptions -- replace with real numbers from the merchant/ops team.
REVIEW_COST_PER_FALSE_POSITIVE = 50.0
DECISION_THRESHOLD = 0.5


def main():
    df = build_features(pd.read_csv(DATA_PATH))
    cut = int(len(df) * 0.8)                                  # last 20% by time is the held-out test set
    train_df, test_df = df.iloc[:cut], df.iloc[cut:]

    # The first members of a ring have no observable history yet, so they are indistinguishable
    # from a couple or a family. Teaching those rows as "fraud" would make the model distrust
    # every small shared group. They get zero training weight (no evidence to learn from) but
    # STAY in the test set, so recall below still counts them as misses.
    has_evidence = (
        (train_df.device_unique_users_30d >= 3) | (train_df.ip_unique_users_30d >= 8)
        | (train_df.user_txn_count_1h >= 5) | (train_df.device_txn_count_1h >= 5)
    )
    weights = np.where((train_df.label == 1) & ~has_evidence, 0.0, 1.0)

    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20, random_state=42,
    ).fit(train_df[FEATURES], train_df.label, sample_weight=weights)

    proba = model.predict_proba(test_df[FEATURES])[:, 1]
    preds = proba > DECISION_THRESHOLD
    tn, fp, fn, tp = confusion_matrix(test_df.label, preds).ravel()
    avg_fraud = test_df.loc[test_df.label == 1, "amount"].mean() if test_df.label.sum() else 0.0
    caught, cost = tp * avg_fraud, fp * REVIEW_COST_PER_FALSE_POSITIVE

    print("=== Held-out test set: last 20% chronologically, never seen in training ===")
    print(f"PR-AUC:              {average_precision_score(test_df.label, proba):.4f}")
    print(f"Precision:           {precision_score(test_df.label, preds, zero_division=0):.4f}")
    print(f"Recall:              {recall_score(test_df.label, preds, zero_division=0):.4f}")
    print(f"Confusion matrix:    TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"Est. fraud caught:   Rs.{caught:,.0f}  ({tp} transactions @ ~Rs.{avg_fraud:,.0f} avg)")
    print(f"Est. review cost:    Rs.{cost:,.0f}  ({fp} legitimate txns flagged @ Rs.{REVIEW_COST_PER_FALSE_POSITIVE:.0f}/review)")
    print(f"Net estimated value: Rs.{caught - cost:,.0f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".tmp")
    joblib.dump({"model": model, "features": FEATURES}, tmp)
    os.replace(tmp, MODEL_PATH)


if __name__ == "__main__":
    main()
