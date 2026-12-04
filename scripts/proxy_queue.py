from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    from openrouter_provider import ProviderError
    from rate_budget import AccountBudget, BudgetStore
    from model_ranker import ModelRanker
    from dispatch_attempt import (
        DispatchAttempt, ChainState, BudgetSnapshot,
        Completed, Retryable, Terminal,
    )
except ModuleNotFoundError:
    from scripts.openrouter_provider import ProviderError
    from scripts.rate_budget import AccountBudget, BudgetStore
    from scripts.model_ranker import ModelRanker
    from scripts.dispatch_attempt import (
        DispatchAttempt, ChainState, BudgetSnapshot,
        Completed, Retryable, Terminal,
    )


ChainResolver = Callable[[str, int], "str | None"]


@dataclass(frozen=True)
class SubmitResult:
    request_id: str
    deduped: bool


@dataclass(frozen=True)
class ProcessResult:
    processed: int
    remaining_capacity: int
    credit_exhausted: bool = False


class ProxyQueue:
    def __init__(
        self,
        db_path: Path,
        rpm_limit: int = 18,
        max_provider_retries: int = 3,
        chain_resolver: ChainResolver | None = None,
        max_attempts_per_model: int = 2,
        max_total_attempts: int = 6,
        lease_seconds: float = 30.0,
        account_budget: "BudgetStore | AccountBudget | None" = None,
        model_ranker: "ModelRanker | None" = None,
    ):
        self.db_path = Path(db_path)
        self.rpm_limit = rpm_limit
        self.account_budget = account_budget
        self.model_ranker = model_ranker
        self.max_provider_retries = max_provider_retries
        self.chain_resolver = chain_resolver
        self.max_attempts_per_model = max_attempts_per_model
        self.max_total_attempts = max_total_attempts
        self.lease_seconds = lease_seconds
        self._model_cooldowns: dict[str, float] = {}
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS requests (
                  request_id TEXT PRIMARY KEY,
                  job_id TEXT NOT NULL,
                  task_key TEXT NOT NULL,
                  stage TEXT NOT NULL,
                  dedupe_key TEXT NOT NULL UNIQUE,
                  payload_json TEXT NOT NULL,
                  status TEXT NOT NULL,
                  result_json TEXT,
                  created_at REAL NOT NULL,
                  started_at REAL,
                  completed_at REAL,
                  error TEXT,
                  attempts INTEGER NOT NULL DEFAULT 0,
                  not_before REAL NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS dispatch_log (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  request_id TEXT NOT NULL,
                  dispatched_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_requests_job_status
                  ON requests(job_id, status);
                CREATE INDEX IF NOT EXISTS idx_requests_status_created
                  ON requests(status, created_at);
                CREATE INDEX IF NOT EXISTS idx_dispatch_time
                  ON dispatch_log(dispatched_at);
                """
            )
            self._ensure_column("requests", "attempts", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("requests", "not_before", "REAL NOT NULL DEFAULT 0")
            self._ensure_column("requests", "chain_position", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("requests", "model_attempts", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_dispatch_log_allows_retries()
            self._conn.commit()
            self.requeue_stale_leases()

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        existing = {
            row["name"]
            for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _ensure_dispatch_log_allows_retries(self) -> None:
        rows = self._conn.execute("PRAGMA table_info(dispatch_log)").fetchall()
        request_id_column = next((row for row in rows if row["name"] == "request_id"), None)
        if request_id_column and int(request_id_column["pk"]) > 0:
            self._conn.executescript(
                """
                ALTER TABLE dispatch_log RENAME TO dispatch_log_old;
                CREATE TABLE dispatch_log (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  request_id TEXT NOT NULL,
                  dispatched_at REAL NOT NULL
                );
                INSERT INTO dispatch_log (request_id, dispatched_at)
                  SELECT request_id, dispatched_at FROM dispatch_log_old;
                DROP TABLE dispatch_log_old;
                CREATE INDEX IF NOT EXISTS idx_dispatch_time
                  ON dispatch_log(dispatched_at);
                """
            )

    def requeue_stale_leases(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        cutoff = now - self.lease_seconds
        with self._lock:
            result = self._conn.execute(
                """
                UPDATE requests
                SET status = 'queued', started_at = NULL
                WHERE status = 'running' AND started_at <= ?
                """,
                (cutoff,),
            )
            self._conn.commit()
            return result.rowcount

    def submit(
        self,
        job_id: str,
        task_key: str,
        stage: str,
        payload: dict[str, Any],
        dedupe_key: str | None = None,
        now: float | None = None,
    ) -> SubmitResult:
        now = time.time() if now is None else now
        dedupe_key = dedupe_key or self._dedupe_key(job_id, stage, payload)
        with self._lock:
            existing = self._conn.execute(
                "SELECT request_id FROM requests WHERE dedupe_key = ?",
                (dedupe_key,),
            ).fetchone()
            if existing:
                return SubmitResult(request_id=existing["request_id"], deduped=True)

            request_id = f"req_{uuid.uuid4().hex[:12]}"
            self._conn.execute(
                """
                INSERT INTO requests (
                  request_id, job_id, task_key, stage, dedupe_key, payload_json,
                  status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    request_id,
                    job_id,
                    task_key,
                    stage,
                    dedupe_key,
                    json.dumps(payload, sort_keys=True),
                    now,
                ),
            )
            self._conn.commit()
            return SubmitResult(request_id=request_id, deduped=False)

    def process_available(
        self,
        now: float | None = None,
        provider: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    ) -> ProcessResult:
        now = time.time() if now is None else now
        self.requeue_stale_leases(now=now)
        # Take a thread-safe snapshot once at the top; use it for all budget decisions.
        _budget_snap = (
            self.account_budget.snapshot()
            if isinstance(self.account_budget, BudgetStore)
            else self.account_budget
        )
        if _budget_snap and _budget_snap.is_credit_exhausted():
            return ProcessResult(processed=0, remaining_capacity=0, credit_exhausted=True)
        with self._lock:
            capacity = self._remaining_capacity(now)
            if capacity <= 0:
                return ProcessResult(processed=0, remaining_capacity=0)

            rows = self._conn.execute(
                """
                SELECT * FROM requests
                WHERE status = 'queued' AND not_before <= ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (now, capacity),
            ).fetchall()
            for row in rows:
                self._conn.execute(
                    "INSERT INTO dispatch_log (request_id, dispatched_at) VALUES (?, ?)",
                    (row["request_id"], now),
                )
                self._conn.execute(
                    """
                    UPDATE requests
                    SET status = 'running',
                        started_at = ?,
                        attempts = attempts + 1,
                        model_attempts = model_attempts + 1
                    WHERE request_id = ?
                    """,
                    (now, row["request_id"]),
                )
            self._conn.commit()

        for row in rows:
            self._dispatch_one(row, provider, now)
            with self._lock:
                self._conn.commit()
        return ProcessResult(processed=len(rows), remaining_capacity=capacity - len(rows))

    def _dispatch_one(
        self,
        row: sqlite3.Row,
        provider: Callable[[dict[str, Any], str], dict[str, Any]] | None,
        now: float,
    ) -> None:
        payload = json.loads(row["payload_json"])
        request_id = row["request_id"]
        # process_available already incremented attempts/model_attempts on the DB row.
        attempts = int(row["attempts"]) + 1
        model_attempts = int(row["model_attempts"]) + 1
        chain_position = int(row["chain_position"])

        _ab = (
            self.account_budget.snapshot()
            if isinstance(self.account_budget, BudgetStore)
            else self.account_budget
        )
        budget_snapshot = BudgetSnapshot(
            credit_exhausted=bool(_ab and _ab.is_credit_exhausted()),
        )
        chain_state = ChainState(
            alias=payload.get("request", {}).get("model", ""),
            chain_position=chain_position,
            model_attempts=model_attempts,
            total_attempts=attempts,
            max_total_attempts=self.max_total_attempts,
            max_attempts_per_model=self.max_attempts_per_model,
            cooldowns=dict(self._model_cooldowns),
        )

        def _provider_or_fake(p, stage):
            return provider(p, stage) if provider else self._fake_openrouter_result(row)

        attempt = DispatchAttempt(
            chain_state=chain_state,
            budget=budget_snapshot,
            chain_resolver=self.chain_resolver,
            ranker=self.model_ranker,
        )
        result = attempt.run(_provider_or_fake, now=now, payload=payload)

        if isinstance(result, Completed):
            with self._lock:
                self._conn.execute(
                    """
                    UPDATE requests
                    SET status = 'completed',
                        completed_at = ?,
                        result_json = ?,
                        error = NULL
                    WHERE request_id = ?
                    """,
                    (time.time(), json.dumps(result.result, sort_keys=True), request_id),
                )
        elif isinstance(result, Retryable):
            self._model_cooldowns.update(result.model_cooldowns)
            with self._lock:
                self._conn.execute(
                    """
                    UPDATE requests
                    SET status = 'queued',
                        not_before = ?,
                        error = ?,
                        completed_at = NULL,
                        chain_position = ?,
                        model_attempts = ?
                    WHERE request_id = ?
                    """,
                    (
                        now + result.retry_after,
                        result.error_message,
                        result.next_chain_position,
                        result.next_model_attempts,
                        request_id,
                    ),
                )
        elif isinstance(result, Terminal):
            self._mark_terminal(request_id, result.error_message, result.reason)

    def _mark_terminal(self, request_id: str, error_message: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE requests
                SET status = ?, completed_at = ?, error = ?
                WHERE request_id = ?
                """,
                (status, time.time(), error_message, request_id),
            )

    def _mark_failed(self, request_id: str, error_message: str) -> None:
        self._mark_terminal(request_id, error_message, "failed")

    def request_status(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT request_id, job_id, task_key, stage, status, result_json, error,
                       created_at, started_at, completed_at, attempts, not_before,
                       chain_position, model_attempts
                FROM requests
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        if result["result_json"]:
            result["result"] = json.loads(result.pop("result_json"))
        else:
            result.pop("result_json")
            result["result"] = None
        return result

    def job_results(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT request_id, task_key, stage, status, result_json, error,
                       created_at, started_at, completed_at, attempts, not_before,
                       chain_position, model_attempts
                FROM requests
                WHERE job_id = ?
                ORDER BY created_at ASC
                """,
                (job_id,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            if item["result_json"]:
                item["result"] = json.loads(item.pop("result_json"))
            else:
                item.pop("result_json")
                item["result"] = None
            results.append(item)
        return results

    def completed_results(self, job_id: str, stage: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT task_key, result_json FROM requests
                WHERE job_id = ? AND stage = ? AND status = 'completed'
                ORDER BY created_at ASC
                """,
                (job_id, stage),
            ).fetchall()
        return [
            {"task_key": row["task_key"], "result": json.loads(row["result_json"])}
            for row in rows
        ]

    def summary(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT stage, status, COUNT(*) AS count FROM requests
                WHERE job_id = ?
                GROUP BY stage, status
                """,
                (job_id,),
            ).fetchall()
        totals: dict[str, int] = {"queued": 0, "running": 0, "completed": 0, "failed": 0, "needs_review": 0}
        by_stage: dict[str, dict[str, int]] = {}
        for row in rows:
            status = row["status"]
            count = int(row["count"])
            totals[status] = totals.get(status, 0) + count
            by_stage.setdefault(row["stage"], {"queued": 0, "running": 0, "completed": 0, "failed": 0, "needs_review": 0})
            by_stage[row["stage"]][status] = by_stage[row["stage"]].get(status, 0) + count
        return {**totals, "by_stage": by_stage}

    def dispatch_counts_by_minute(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT CAST(dispatched_at / 60 AS INTEGER) AS minute_bucket, COUNT(*) AS count
                FROM dispatch_log
                JOIN requests USING (request_id)
                WHERE requests.job_id = ?
                GROUP BY minute_bucket
                ORDER BY minute_bucket ASC
                """,
                (job_id,),
            ).fetchall()
        return [{"minute_bucket": int(row["minute_bucket"]), "count": int(row["count"])} for row in rows]

    def max_rolling_dispatches(self, job_id: str, window_seconds: int = 60) -> int:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT dispatched_at
                FROM dispatch_log
                JOIN requests USING (request_id)
                WHERE requests.job_id = ?
                ORDER BY dispatched_at ASC
                """,
                (job_id,),
            ).fetchall()
        times = [float(row["dispatched_at"]) for row in rows]
        max_count = 0
        for start in times:
            count = sum(1 for value in times if start <= value < start + window_seconds)
            max_count = max(max_count, count)
        return max_count

    def _remaining_capacity(self, now: float) -> int:
        cutoff = now - 60
        row = self._conn.execute(
            "SELECT COUNT(*) AS count FROM dispatch_log WHERE dispatched_at > ?",
            (cutoff,),
        ).fetchone()
        used = int(row["count"])
        return max(0, self.rpm_limit - used)

    def remaining_capacity(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        with self._lock:
            return self._remaining_capacity(now)

    def record_dispatch(self, request_id: str | None = None, now: float | None = None) -> str:
        now = time.time() if now is None else now
        request_id = request_id or f"sync_{uuid.uuid4().hex[:12]}"
        with self._lock:
            if self._remaining_capacity(now) <= 0:
                raise RuntimeError("rate limit queue is full")
            self._conn.execute(
                "INSERT INTO dispatch_log (request_id, dispatched_at) VALUES (?, ?)",
                (request_id, now),
            )
            self._conn.commit()
        return request_id

    def _fake_openrouter_result(self, row: sqlite3.Row) -> dict[str, Any]:
        payload = json.loads(row["payload_json"])
        option_index = int(payload.get("option_index", 0))
        stage = row["stage"]
        if stage == "classify":
            score = 100 - (option_index * 7 % 41)
            return {
                "decision": "promising" if score >= 75 else "reject",
                "score": score,
                "reason": f"Fake classification for option {option_index}",
            }
        if stage == "deeper":
            return {
                "decision": "needs-final-compare",
                "score": int(payload.get("score", 80)) + 3,
                "reason": f"Fake deeper analysis for {payload.get('source_task_key')}",
            }
        return {
            "decision": "alert-if-under-threshold",
            "score": int(payload.get("score", 85)),
            "reason": "Fake final comparison result",
        }

    def needs_review_items(self, job_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if job_id:
                rows = self._conn.execute(
                    """
                    SELECT request_id, job_id, task_key, stage, error, created_at, completed_at,
                           payload_json
                    FROM requests
                    WHERE status = 'needs_review' AND job_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (job_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT request_id, job_id, task_key, stage, error, created_at, completed_at,
                           payload_json
                    FROM requests
                    WHERE status = 'needs_review'
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        items = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            model = (payload.get("request") or payload).get("model", "unknown")
            items.append({
                "request_id": row["request_id"],
                "job_id": row["job_id"],
                "task_key": row["task_key"],
                "stage": row["stage"],
                "model": model,
                "error": row["error"],
                "created_at": row["created_at"],
                "completed_at": row["completed_at"],
            })
        return items

    def purge_old(self, older_than_seconds: float, statuses: tuple[str, ...] = ("completed", "failed")) -> int:
        cutoff = time.time() - older_than_seconds
        with self._lock:
            result = self._conn.execute(
                f"""
                DELETE FROM requests
                WHERE status IN ({','.join('?' for _ in statuses)})
                AND completed_at IS NOT NULL
                AND completed_at < ?
                """,
                (*statuses, cutoff),
            )
            self._conn.commit()
            return result.rowcount

    @staticmethod
    def _dedupe_key(job_id: str, stage: str, payload: dict[str, Any]) -> str:
        material = json.dumps({"job_id": job_id, "stage": stage, "payload": payload}, sort_keys=True)
        return hashlib.sha256(material.encode("utf-8")).hexdigest()
