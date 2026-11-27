"""
Single source of truth for turning model/graph/rule signals into a final risk score
and an advisory action. The live scorer (src/scoring.py) and the historical analytics
(app/dashboard_api.py) both call combine_scores(), so they can never disagree.
"""

import numpy as np

MODEL_WEIGHT = 0.60
GRAPH_WEIGHT = 0.25
RULE_WEIGHT = 0.15

REVIEW_THRESHOLD = 0.50
STEP_UP_THRESHOLD = 0.80

# Policy: STEP-UP verification needs device-level evidence (3+ other accounts on the
# device in 30 days). IP-only sharing (a cafe, an office, a proxy farm) and single-
# account bursts are ambiguous, so the strongest action for them is REVIEW.
STEP_UP_MIN_DEVICE_USERS = 3


def combine_scores(model_score, graph_score, rule_score, device_users_30d=None):
    """Works on single numbers or numpy arrays."""
    blended = np.clip(
        MODEL_WEIGHT * np.asarray(model_score, dtype=float)
        + GRAPH_WEIGHT * np.asarray(graph_score, dtype=float)
        + RULE_WEIGHT * np.asarray(rule_score, dtype=float),
        0.0, 1.0,
    )
    if device_users_30d is not None:
        capped = np.minimum(blended, STEP_UP_THRESHOLD - 0.01)
        blended = np.where(np.asarray(device_users_30d) < STEP_UP_MIN_DEVICE_USERS, capped, blended)
    return blended if blended.ndim else float(blended)


def choose_action(final_score: float) -> str:
    if final_score >= STEP_UP_THRESHOLD:
        return "step_up"
    if final_score >= REVIEW_THRESHOLD:
        return "review"
    return "allow"
