"""TraceRecorder — structured per-request lifecycle tracing backed by SQLite."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class TraceRecorder:
    """Record and query structured trace events per request ID.

    The traces table is created/migrated in the shared proxy SQLite database.
    """

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  request_id TEXT NOT NULL,
                  sequence INTEGER NOT NULL,
                  ts REAL NOT NULL,
                  module TEXT NOT NULL,
                  event_type TEXT NOT NULL,
                  message TEXT NOT NULL,
                  details TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_traces_request_seq
                  ON traces(request_id, sequence);
                """
            )
            self._conn.commit()

    def record(
        self,
        request_id: str,
        module: str,
        event_type: str,
        message: str,
        details: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> int:
        """Insert a trace event and return its sequence number."""
        ts = now if now is not None else time.time()
        details_json = json.dumps(details, sort_keys=True) if details is not None else None
        with self._lock:
            # Determine next sequence number for this request.
            row = self._conn.execute(
                "SELECT COALESCE(MAX(sequence), -1) AS max_seq FROM traces WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            seq = int(row["max_seq"]) + 1
            self._conn.execute(
                """
                INSERT INTO traces (request_id, sequence, ts, module, event_type, message, details)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (request_id, seq, ts, module, event_type, message, details_json),
            )
            self._conn.commit()
        return seq

    def get_events(self, request_id: str, after: int = -1) -> list[dict[str, Any]]:
        """Return events with sequence > after, ordered by sequence ascending."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, request_id, sequence, ts, module, event_type, message, details
                FROM traces
                WHERE request_id = ? AND sequence > ?
                ORDER BY sequence ASC
                """,
                (request_id, after),
            ).fetchall()
        result = []
        for row in rows:
            event = {
                "id": row["id"],
                "request_id": row["request_id"],
                "sequence": row["sequence"],
                "ts": row["ts"],
                "module": row["module"],
                "event_type": row["event_type"],
                "message": row["message"],
                "details": json.loads(row["details"]) if row["details"] else None,
            }
            result.append(event)
        return result

    def purge_for_request(self, request_id: str) -> int:
        """Delete all trace events for a request. Returns count deleted."""
        with self._lock:
            result = self._conn.execute(
                "DELETE FROM traces WHERE request_id = ?",
                (request_id,),
            )
            self._conn.commit()
            return result.rowcount
