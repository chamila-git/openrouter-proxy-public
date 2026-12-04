"""Continuous model ranking: tracks per-alias stats and reorders fallback chains."""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_FAILURE_CLASSES = ("rate_limited", "server_error", "timeout", "empty_response", "invalid_response", "other")
_DEFAULT_SCORE = 0.65
_RECENCY_WINDOWS = ((86400, 1.0), (604800, 0.85), (2592000, 0.6))  # 1d, 7d, 30d


def _recency_factor(last_success_at: float, now: float) -> float:
    if last_success_at <= 0:
        return 0.3
    age = now - last_success_at
    for window, factor in _RECENCY_WINDOWS:
        if age <= window:
            return factor
    return 0.3


class ModelRanker:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cols = " ".join(f"failures_{fc} INTEGER NOT NULL DEFAULT 0," for fc in _FAILURE_CLASSES)
        self._conn.executescript(f"""
            CREATE TABLE IF NOT EXISTS model_stats (
              alias TEXT PRIMARY KEY,
              attempts INTEGER NOT NULL DEFAULT 0,
              successes INTEGER NOT NULL DEFAULT 0,
              {cols}
              total_latency_ms REAL NOT NULL DEFAULT 0,
              last_success_at REAL NOT NULL DEFAULT 0,
              last_used_at REAL NOT NULL DEFAULT 0
            );
        """)
        self._conn.commit()

    def _ensure_row(self, alias: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO model_stats (alias) VALUES (?)", (alias,)
        )

    def record_success(self, alias: str, latency_ms: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            self._ensure_row(alias)
            self._conn.execute(
                """UPDATE model_stats
                   SET attempts = attempts + 1,
                       successes = successes + 1,
                       total_latency_ms = total_latency_ms + ?,
                       last_success_at = ?,
                       last_used_at = ?
                   WHERE alias = ?""",
                (latency_ms, now, now, alias),
            )
            self._conn.commit()

    def record_failure(self, alias: str, failure_class: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        fc = failure_class if failure_class in _FAILURE_CLASSES else "other"
        col = f"failures_{fc}"
        with self._lock:
            self._ensure_row(alias)
            self._conn.execute(
                f"""UPDATE model_stats
                    SET attempts = attempts + 1,
                        {col} = {col} + 1,
                        last_used_at = ?
                    WHERE alias = ?""",
                (now, alias),
            )
            self._conn.commit()

    def score(self, alias: str, now: float | None = None) -> float:
        now = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT attempts, successes, last_success_at FROM model_stats WHERE alias = ?",
                (alias,),
            ).fetchone()
        if not row or row["attempts"] == 0:
            return _DEFAULT_SCORE
        success_rate = row["successes"] / row["attempts"]
        recency = _recency_factor(row["last_success_at"], now)
        return success_rate * recency

    def sorted_aliases(self, aliases: list[str], now: float | None = None) -> list[str]:
        now = time.time() if now is None else now
        scored = [(a, self.score(a, now)) for a in aliases]
        # stable sort: ties preserve original order
        scored.sort(key=lambda x: x[1], reverse=True)
        return [a for a, _ in scored]

    def stats(self, alias: str, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM model_stats WHERE alias = ?", (alias,)
            ).fetchone()
        if not row:
            return {"alias": alias, "attempts": 0, "successes": 0,
                    "avg_latency_ms": None, "score": _DEFAULT_SCORE,
                    **{f"failures_{fc}": 0 for fc in _FAILURE_CLASSES}}
        d = dict(row)
        attempts = d["attempts"]
        d["avg_latency_ms"] = (d["total_latency_ms"] / attempts) if attempts > 0 else None
        d["score"] = self.score(alias, now)
        return d

    def all_stats(self, now: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else now
        with self._lock:
            rows = self._conn.execute(
                "SELECT alias FROM model_stats ORDER BY alias"
            ).fetchall()
        return [self.stats(row["alias"], now) for row in rows]

    @staticmethod
    def classify_failure(exc: Exception) -> str:
        status = getattr(exc, "status_code", None)
        if status == 429:
            return "rate_limited"
        if isinstance(status, int) and status >= 500:
            return "server_error"
        msg = str(exc).lower()
        if "timeout" in msg or "timed out" in msg:
            return "timeout"
        if "missing assistant content" in msg or "empty" in msg:
            return "empty_response"
        if "envelope error" in msg or "not a dict" in msg:
            return "invalid_response"
        return "other"
