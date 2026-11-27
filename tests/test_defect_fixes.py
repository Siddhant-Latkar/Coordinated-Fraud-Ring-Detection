"""
Regression tests for the five defects found during functional testing.

Each test reproduces the original failure, so it fails on the old code and
passes on the fixed code:

  1. amount NaN / -Infinity returned HTTP 500 instead of 422
  2. timestamps with a non-UTC offset scrambled the time windows
  3. whitespace-only identifiers were accepted by the API
  4. GET /transactions answered 404 instead of 405
  5. (React) Reset left the old validation message on screen -- this one is
     browser-only and is covered by the Playwright run, not here.
"""

import os
import tempfile
import uuid

import pytest

_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
os.environ.setdefault("RISK_DB_PATH", _tmp_db.name)

from datetime import datetime, timedelta, timezone  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402
from src.database import initialize_database, to_iso  # noqa: E402
from src.scoring import InvalidTransactionError, score_transaction  # noqa: E402

initialize_database()

client = TestClient(app)


def tag():
    return uuid.uuid4().hex[:8]


def txn(**overrides):
    t = tag()
    payload = {
        "user_id": f"u_{t}",
        "device_id": f"d_{t}",
        "ip_id": f"ip_{t}",
        "merchant_id": f"m_{t}",
        "amount": 500,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------- defect 1

RAW = '{{"user_id":"u","device_id":"d","ip_id":"i","merchant_id":"m","amount":{amount}}}'


@pytest.mark.parametrize("token", ["NaN", "-Infinity"])
def test_nan_and_negative_infinity_amount_give_clean_422(token):
    response = client.post(
        "/transactions",
        content=RAW.format(amount=token),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail[0]["loc"][-1] == "amount"
    # The rejected value must not be echoed back (that is what crashed before).
    assert "input" not in detail[0]


def test_positive_infinity_is_still_a_clean_4xx():
    response = client.post(
        "/transactions",
        content=RAW.format(amount="Infinity"),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400


def test_normal_validation_errors_keep_the_shape_the_frontend_reads():
    payload = txn()
    payload.pop("user_id")
    response = client.post("/transactions", json=payload)

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "user_id"]
    assert isinstance(error["msg"], str) and error["msg"]


# ---------------------------------------------------------------- defect 2

def test_to_iso_always_returns_utc():
    aware = datetime(2026, 3, 1, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    naive = datetime(2026, 3, 1, 4, 30)

    assert to_iso(aware) == "2026-03-01T04:30:00.000000+00:00"
    assert to_iso(naive) == "2026-03-01T04:30:00.000000+00:00"


def test_non_utc_offset_is_converted_and_later_transaction_sees_earlier_one():
    """10:00+05:30 is 04:30 UTC, i.e. 30 minutes BEFORE 05:00 UTC."""
    t = tag()
    shared = {"device_id": f"tz_d_{t}", "ip_id": f"tz_ip_{t}"}

    first = client.post("/transactions", json=txn(user_id=f"tz_a_{t}", timestamp="2026-03-01T10:00:00+05:30", **shared)).json()
    second = client.post("/transactions", json=txn(user_id=f"tz_b_{t}", timestamp="2026-03-01T05:00:00+00:00", **shared)).json()

    assert first["timestamp"] == "2026-03-01T04:30:00.000000+00:00"
    assert second["entity_stats_24h"]["device_unique_users_24h"] == 1
    assert second["entity_stats_24h"]["ip_unique_users_24h"] == 1


def test_earlier_instant_does_not_see_a_later_one_across_offsets():
    t = tag()
    shared = {"device_id": f"tzr_d_{t}", "ip_id": f"tzr_ip_{t}"}

    client.post("/transactions", json=txn(user_id=f"tzr_a_{t}", timestamp="2026-03-01T10:00:00+05:30", **shared))  # 04:30Z
    earlier = client.post("/transactions", json=txn(user_id=f"tzr_b_{t}", timestamp="2026-03-01T04:00:00+00:00", **shared)).json()

    assert earlier["entity_stats_24h"]["device_unique_users_24h"] == 0


def test_naive_timestamp_is_treated_as_utc():
    result = client.post("/transactions", json=txn(timestamp="2026-02-01T10:00:00")).json()
    assert result["timestamp"] == "2026-02-01T10:00:00.000000+00:00"


def test_scoring_layer_rejects_an_unparseable_timestamp_string():
    with pytest.raises(InvalidTransactionError):
        score_transaction({**txn(), "timestamp": "not-a-date"})


# ---------------------------------------------------------------- defect 3

@pytest.mark.parametrize("field", ["user_id", "device_id", "ip_id", "merchant_id"])
@pytest.mark.parametrize("blank", ["   ", "\t", " \n "])
def test_whitespace_only_identifiers_are_rejected(field, blank):
    response = client.post("/transactions", json=txn(**{field: blank}))
    assert response.status_code == 422


def test_padded_identifiers_are_trimmed_before_storing():
    t = tag()
    client.post("/transactions", json=txn(user_id=f"  pad_{t}  "))

    rows = client.get("/api/live", params={"limit": 2000}).json()["rows"]
    stored = [r["user_id"] for r in rows if t in r["user_id"]]
    assert stored == [f"pad_{t}"]


def test_scoring_layer_also_rejects_blank_identifiers():
    for field in ("user_id", "device_id", "ip_id", "merchant_id"):
        with pytest.raises(InvalidTransactionError):
            score_transaction({**txn(), field: "   "})


# ---------------------------------------------------------------- defect 4

def test_get_on_transactions_is_405_with_allow_header():
    response = client.get("/transactions")
    assert response.status_code == 405
    assert response.headers["allow"] == "POST"


def test_post_to_transactions_still_works_after_the_405_route():
    assert client.post("/transactions", json=txn()).status_code == 200
