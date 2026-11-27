"""
SQLite-backed transaction store + windowed entity statistics.

* The database lives in <project>/data/ whatever directory the server is launched
  from (override with RISK_DB_PATH). The schema is created on demand, so a deleted
  file is recreated instead of failing until restart.
* All time-window maths happens in Python; the SQL only compares ISO-8601 strings, so
  it is portable (e.g. to Postgres TIMESTAMPTZ) and every stored timestamp is UTC.
* get_entity_stats() is generated from the single spec in src/features.py, so it can
  never disagree with how the model was trained.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.features import STAT_SPEC, WINDOWS

ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = Path(os.environ.get("RISK_DB_PATH") or ROOT / "data" / "risk_manager.db")

_WINDOW_DELTAS = {name: delta.to_pytimedelta() for name, delta in WINDOWS.items()}
_SCHEMA_READY: set = set()


def to_iso(dt: datetime) -> str:
    """
    Canonical timestamp: always UTC, always with microseconds, so two stored strings
    compare correctly as plain text (a naive datetime is taken to be UTC).
    """
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="microseconds")


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _connect():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _create_schema():
    connection = _connect()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                user_id TEXT NOT NULL,
                device_id TEXT NOT NULL,
                ip_id TEXT NOT NULL,
                merchant_id TEXT NOT NULL,
                amount REAL NOT NULL,
                model_score REAL NOT NULL,
                graph_score REAL NOT NULL,
                rule_score REAL NOT NULL,
                final_risk_score REAL NOT NULL,
                action TEXT NOT NULL,
                evidence TEXT NOT NULL
            )
        """)
        connection.execute("CREATE INDEX IF NOT EXISTS idx_tx_ts ON transactions(timestamp)")
        for column in ("user_id", "device_id", "ip_id", "merchant_id"):
            # (entity, timestamp): every history lookup is an index range scan
            connection.execute(f"CREATE INDEX IF NOT EXISTS idx_tx_{column}_ts ON transactions({column}, timestamp)")
        connection.commit()
    finally:
        connection.close()
    _SCHEMA_READY.add(str(DATABASE_PATH))


def initialize_database():
    _create_schema()


@contextmanager
def get_connection():
    if str(DATABASE_PATH) not in _SCHEMA_READY or not DATABASE_PATH.exists():
        _create_schema()
    connection = _connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def insert_transaction(record: dict):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO transactions (
                transaction_id, timestamp, user_id, device_id, ip_id, merchant_id, amount,
                model_score, graph_score, rule_score, final_risk_score, action, evidence
            ) VALUES (
                :transaction_id, :timestamp, :user_id, :device_id, :ip_id, :merchant_id, :amount,
                :model_score, :graph_score, :rule_score, :final_risk_score, :action, :evidence
            )
        """, record)


def get_entity_stats(user_id: str, device_id: str, ip_id: str, merchant_id: str, timestamp: str) -> dict:
    """History STRICTLY BEFORE `timestamp`, one value per entry of STAT_SPEC (same names, same meaning)."""
    values = {"user_id": user_id, "device_id": device_id, "ip_id": ip_id, "merchant_id": merchant_id}
    now = parse_iso(to_iso(parse_iso(timestamp)))
    now_iso = to_iso(now)

    stats = {}
    with get_connection() as connection:
        for name, entity, count_col, window in STAT_SPEC:
            expression = "COUNT(*)" if count_col is None else f"COUNT(DISTINCT {count_col})"
            row = connection.execute(
                f"SELECT {expression} FROM transactions WHERE {entity} = ? AND timestamp >= ? AND timestamp < ?",
                (values[entity], to_iso(now - _WINDOW_DELTAS[window]), now_iso),
            ).fetchone()
            stats[name] = int(row[0])
    return stats


def get_transaction_by_id(transaction_id: str):
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)).fetchone()
    return dict(row) if row else None


def get_recent_transactions(limit: int = 200):
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM transactions ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]
