"""
Tests for the read-only endpoints behind the React dashboard
(app/dashboard_api.py) and for serving the built frontend.

A throwaway database is used so the real demo data is never touched.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
os.environ.setdefault("RISK_DB_PATH", _tmp_db.name)

from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402
from src.database import initialize_database  # noqa: E402
from src.features import FEATURES  # noqa: E402

initialize_database()

client = TestClient(app)

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_INDEX = ROOT / "frontend" / "dist" / "index.html"
DATA = pd.read_csv(ROOT / "data" / "transactions.csv")          # the numbers below come from the data, not from memory


def test_live_reflects_a_scored_transaction():
    scored = client.post("/transactions", json={
        "user_id": "dash_u1", "device_id": "dash_d1", "ip_id": "dash_ip1",
        "merchant_id": "dash_m1", "amount": 500,
    }).json()

    live = client.get("/api/live").json()

    assert live["metrics"]["total"] >= 1
    assert len(live["histogram"]) == 20
    match = [r for r in live["rows"] if r["transaction_id"] == scored["transaction_id"]]
    assert len(match) == 1
    assert isinstance(match[0]["evidence"], list) and match[0]["evidence"]
    assert match[0]["action"] == scored["action"]


def test_history_totals_are_consistent():
    data = client.get("/api/history").json()
    m = data["metrics"]

    assert m["total"] == len(DATA)
    assert m["fraud"] == int(DATA.label.sum())
    assert m["allow"] + m["review"] + m["step_up"] == m["total"]
    assert len(data["rows"]) == 200
    assert sum(b["allow"] + b["review"] + b["step_up"] for b in data["histogram"]) == m["total"]


def test_history_filters_apply_to_metrics_and_charts():
    only_fraud_step_up = client.get("/api/history", params={"action": "step_up", "label": "1"}).json()
    m = only_fraud_step_up["metrics"]
    assert m["total"] == m["fraud"] == m["step_up"] > 0
    assert m["allow"] == 0 and m["review"] == 0
    assert sum(b["step_up"] for b in only_fraud_step_up["histogram"]) == m["total"]

    # An empty selection means "nothing", not "everything".
    nothing = client.get("/api/history", params={"action": "", "label": "0,1"}).json()
    assert nothing["metrics"]["total"] == 0
    assert nothing["rows"] == []


def test_history_detail_has_evidence_and_unknown_id_is_404():
    top = client.get("/api/history").json()["rows"][0]

    detail = client.get(f"/api/history/{top['transaction_id']}").json()
    assert detail["transaction_id"] == top["transaction_id"]
    assert detail["evidence"][0].startswith("ML model score")
    assert len(detail["timeline"]) >= 1

    assert client.get("/api/history/does_not_exist").status_code == 404


def test_suspicious_entities_are_found():
    data = client.get("/api/suspicious").json()
    assert len(data["devices"]) > 0 and len(data["ips"]) > 0
    assert all(row["users"] > 1 for row in data["devices"])


def test_model_metrics_are_the_honest_held_out_numbers():
    m = client.get("/api/model-metrics").json()
    c = m["confusion"]

    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == m["test_size"] == len(DATA) // 5
    assert m["train_size"] + m["test_size"] == m["dataset"]["transactions"]
    assert m["pr_auc"] > 0.7 and m["recall"] > 0.6 and m["precision"] > 0.9      # honest floor on the harder, varied data
    assert len(m["features"]) == len(FEATURES) == 17
    assert m["blend"]["model"] + m["blend"]["graph"] + m["blend"]["rules"] == pytest.approx(1.0)


@pytest.mark.skipif(not FRONTEND_INDEX.exists(), reason="frontend not built")
def test_built_frontend_is_served_and_api_routes_still_win():
    page = client.get("/")
    assert page.status_code == 200
    assert 'id="root"' in page.text

    # The static mount must not swallow API routes.
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/model-metrics").status_code == 200
