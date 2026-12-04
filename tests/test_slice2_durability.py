"""Slice 2 durability tests: lease/requeue, needs_review terminal state, timeouts, per-model cooldowns."""
from __future__ import annotations

import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from proxy_queue import ProxyQueue
from openrouter_provider import ProviderError


def _make_queue(tmp_path: Path, **kw) -> ProxyQueue:
    return ProxyQueue(
        db_path=tmp_path / "test.sqlite3",
        rpm_limit=100,
        max_attempts_per_model=kw.pop("max_attempts_per_model", 2),
        max_total_attempts=kw.pop("max_total_attempts", 6),
        lease_seconds=kw.pop("lease_seconds", 10),
        **kw,
    )


def _submit(q: ProxyQueue, job_id: str = "job1", model: str = "nemotron-free") -> str:
    return q.submit(job_id, "task1", "classify", {"request": {"model": model, "messages": []}}).request_id


def _simple_resolve(alias: str, pos: int) -> str | None:
    chain: dict[str, list[str]] = {"nemotron-free": ["nemotron-free", "llama-3.3-70b-free"]}
    options = chain.get(alias, [alias])
    return options[pos] if pos < len(options) else None


# ── Lease / requeue ────────────────────────────────────────────────────────────

def test_requeue_stale_lease_explicit_call(tmp_path):
    """requeue_stale_leases() recovers a stuck running row."""
    q = _make_queue(tmp_path)
    rid = _submit(q)
    with q._lock:
        q._conn.execute(
            "UPDATE requests SET status='running', started_at=? WHERE request_id=?",
            (time.time() - 60, rid),
        )
        q._conn.commit()
    requeued = q.requeue_stale_leases()
    assert requeued == 1
    assert q.request_status(rid)["status"] == "queued"


def test_requeue_stale_lease_on_startup(tmp_path):
    """Stale running rows are recovered automatically when ProxyQueue is initialised."""
    db = tmp_path / "test.sqlite3"
    q1 = ProxyQueue(db_path=db, rpm_limit=100, lease_seconds=10)
    rid = q1.submit("job1", "task1", "classify", {"request": {"model": "nemotron-free", "messages": []}}).request_id
    with q1._lock:
        q1._conn.execute(
            "UPDATE requests SET status='running', started_at=? WHERE request_id=?",
            (time.time() - 60, rid),
        )
        q1._conn.commit()
    q1._conn.close()
    q2 = ProxyQueue(db_path=db, rpm_limit=100, lease_seconds=10)
    assert q2.request_status(rid)["status"] == "queued"


def test_recent_running_rows_not_requeued(tmp_path):
    """Running rows within the lease window are left alone."""
    q = _make_queue(tmp_path)
    rid = _submit(q)
    with q._lock:
        q._conn.execute(
            "UPDATE requests SET status='running', started_at=? WHERE request_id=?",
            (time.time() - 5, rid),  # 5s ago, lease=10s → still within window
        )
        q._conn.commit()
    requeued = q.requeue_stale_leases()
    assert requeued == 0
    assert q.request_status(rid)["status"] == "running"


# ── needs_review terminal state ────────────────────────────────────────────────

def test_budget_exhausted_becomes_needs_review(tmp_path):
    """When the total attempt budget is exhausted, the request becomes needs_review (not failed)."""
    def failing(payload, stage):
        raise ProviderError("upstream idle timeout exceeded", retryable=True, status_code=504)

    q = _make_queue(tmp_path, max_total_attempts=2, max_attempts_per_model=2)
    rid = _submit(q)
    now = 1_000.0
    for _ in range(6):
        q.process_available(now=now, provider=failing)
        now += 35.0
    status = q.request_status(rid)
    assert status["status"] == "needs_review", f"got {status['status']}"
    assert status["error"]


def test_chain_exhausted_becomes_needs_review(tmp_path):
    """When the model chain is exhausted, the request becomes needs_review (not failed)."""
    def failing(payload, stage):
        raise ProviderError("provider timeout", retryable=True, status_code=504)

    def resolve_single(alias: str, pos: int) -> str | None:
        return alias if pos == 0 else None  # chain of length 1

    q = _make_queue(tmp_path, max_total_attempts=6, max_attempts_per_model=2, chain_resolver=resolve_single)
    rid = _submit(q)
    now = 1_000.0
    for _ in range(8):
        q.process_available(now=now, provider=failing)
        now += 35.0
    status = q.request_status(rid)
    assert status["status"] == "needs_review", f"got {status['status']}"


def test_non_retryable_is_still_failed(tmp_path):
    """Non-retryable errors (e.g. 400 DEGRADED) remain status=failed, not needs_review."""
    def bad_request(payload, stage):
        raise ProviderError("DEGRADED function cannot be invoked", retryable=False, status_code=400)

    q = _make_queue(tmp_path)
    rid = _submit(q)
    q.process_available(now=1_000.0, provider=bad_request)
    assert q.request_status(rid)["status"] == "failed"


# ── Provider call timeouts ─────────────────────────────────────────────────────

def test_socket_timeout_is_retryable(tmp_path):
    """socket.timeout raised by provider → request is retried and succeeds."""
    calls = [0]

    def timeout_then_ok(payload, stage):
        calls[0] += 1
        if calls[0] < 2:
            raise socket.timeout("connection timed out")
        return {"choices": [{"message": {"content": "ok"}}]}

    q = _make_queue(tmp_path)
    rid = _submit(q)
    now = 1_000.0
    for _ in range(4):
        q.process_available(now=now, provider=timeout_then_ok)
        now += 35.0
    assert q.request_status(rid)["status"] == "completed"
    assert calls[0] == 2  # one timeout, then success


# ── Per-model cooldowns ────────────────────────────────────────────────────────

def test_per_model_cooldown_skips_cooled_model(tmp_path):
    """After a 429 on model A, a new request skips A (still cooled) and uses the B fallback."""
    dispatched: list[str] = []

    def provider(payload, stage):
        model = payload.get("request", {}).get("model", "?")
        dispatched.append(model)
        if model == "nemotron-free":
            raise ProviderError("rate limited", retryable=True, status_code=429, retry_after=60.0)
        return {"choices": [{"message": {"content": "ok"}}]}

    q = _make_queue(tmp_path, chain_resolver=_simple_resolve, max_attempts_per_model=2, max_total_attempts=6)

    # First request — nemotron-free → 429, cooldown recorded until now+60
    _submit(q, job_id="job1")
    q.process_available(now=1_000.0, provider=provider)
    assert dispatched[-1] == "nemotron-free"

    # Second request — submitted while nemotron still cooled (until 1060)
    rid2 = _submit(q, job_id="job2")
    q.process_available(now=1_001.0, provider=provider)

    status2 = q.request_status(rid2)
    assert status2["status"] == "completed", f"got {status2['status']}, dispatched={dispatched}"
    assert dispatched[-1] == "llama-3.3-70b-free", f"expected llama fallback, got {dispatched}"
