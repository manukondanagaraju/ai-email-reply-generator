"""SQLite persistence layer for the Email Reply Generator.

Stores every generation request and every feedback event so that the
evaluation / analytics endpoints can report aggregate statistics
(request counts, average latency per model, average user rating).

The DB file lives at ``backend/data/app.db``. The directory is created
on first use so a fresh clone works without manual setup.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Optional

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# backend/app/db.py  ->  backend/
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_BACKEND_DIR, "data")
DB_PATH = os.path.join(_DATA_DIR, "app.db")

# sqlite3 connections are not safe to share across threads by default; FastAPI
# runs handlers in a threadpool, so we guard writes with a lock and open the
# connection with check_same_thread=False.
_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> sqlite3.Connection:
    """Return a lazily-initialised singleton connection."""
    global _conn
    if _conn is None:
        os.makedirs(_DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
    return _conn


def init_db() -> None:
    """Create tables if they do not already exist."""
    conn = get_conn()
    with _lock:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id         TEXT PRIMARY KEY,
                ts         TEXT NOT NULL,
                model      TEXT NOT NULL,
                tone       TEXT NOT NULL,
                email_text TEXT NOT NULL,
                reply      TEXT NOT NULL,
                latency_ms REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ts         TEXT NOT NULL,
                request_id TEXT NOT NULL,
                rating     INTEGER,
                thumbs     TEXT,
                comment    TEXT
            )
            """
        )
        conn.commit()


def insert_request(
    request_id: str,
    model: str,
    tone: str,
    email_text: str,
    reply: str,
    latency_ms: float,
) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            "INSERT INTO requests (id, ts, model, tone, email_text, reply, latency_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (request_id, _now_iso(), model, tone, email_text, reply, latency_ms),
        )
        conn.commit()


def insert_feedback(
    request_id: str,
    rating: Optional[int],
    thumbs: Optional[str],
    comment: Optional[str],
) -> None:
    conn = get_conn()
    with _lock:
        conn.execute(
            "INSERT INTO feedback (ts, request_id, rating, thumbs, comment) "
            "VALUES (?, ?, ?, ?, ?)",
            (_now_iso(), request_id, rating, thumbs, comment),
        )
        conn.commit()


def get_stats() -> dict[str, Any]:
    """Aggregate stats used by the /stats endpoint."""
    conn = get_conn()
    with _lock:
        total_requests = conn.execute("SELECT COUNT(*) AS c FROM requests").fetchone()["c"]
        total_feedback = conn.execute("SELECT COUNT(*) AS c FROM feedback").fetchone()["c"]

        by_model_rows = conn.execute(
            "SELECT model, COUNT(*) AS n, AVG(latency_ms) AS avg_latency_ms "
            "FROM requests GROUP BY model ORDER BY n DESC"
        ).fetchall()

        avg_rating_row = conn.execute(
            "SELECT AVG(rating) AS avg_rating FROM feedback WHERE rating IS NOT NULL"
        ).fetchone()

        thumbs_rows = conn.execute(
            "SELECT thumbs, COUNT(*) AS n FROM feedback "
            "WHERE thumbs IS NOT NULL GROUP BY thumbs"
        ).fetchall()

    by_model = [
        {
            "model": r["model"],
            "count": r["n"],
            "avg_latency_ms": round(r["avg_latency_ms"], 2) if r["avg_latency_ms"] is not None else None,
        }
        for r in by_model_rows
    ]
    thumbs = {r["thumbs"]: r["n"] for r in thumbs_rows}

    return {
        "total_requests": total_requests,
        "total_feedback": total_feedback,
        "avg_rating": round(avg_rating_row["avg_rating"], 3)
        if avg_rating_row["avg_rating"] is not None
        else None,
        "by_model": by_model,
        "thumbs": thumbs,
    }
