"""Tests for the bounded-collect sync chat path and chat-free alias.

Tests drive the HTTP seam: POST /v1/chat/completions with fake queues.
No SQLite, no real provider, no background threads required.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from scripts.server import ProxyState, make_handler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(state: ProxyState):
    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.05)
    return server, port


def _post(port: int, body: dict, token: str = "tok") -> tuple[int, dict]:
    data = json.dumps(body).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request(
        "POST",
        "/v1/chat/completions",
        data,
        {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "Content-Length": str(len(data)),
        },
    )
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def _post_stream(port: int, body: dict, token: str = "tok") -> tuple[int, str, str]:
    data = json.dumps(body).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request(
        "POST",
        "/v1/chat/completions",
        data,
        {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "Content-Length": str(len(data)),
        },
    )
    response = conn.getresponse()
    return response.status, response.getheader("Content-Type", ""), response.read().decode()


def _state(queue, deadline: float = 5.0) -> ProxyState:
    class _FakeProvider:
        models = {"chat-free": {}}
        def __call__(self, payload, stage):
            return {"choices": [{"message": {"content": "ok"}}]}
    return ProxyState(
        queue=queue,
        provider=_FakeProvider(),
        token="tok",
        sync_deadline=deadline,
    )


# ---------------------------------------------------------------------------
# Fake queues
# ---------------------------------------------------------------------------

class _SuccessQueue:
    """Immediately completes."""
    _id = "sync-ok-1"
    def remaining_capacity(self, now): return 10
    def submit(self, **kw): return SimpleNamespace(request_id=self._id, deduped=False)
    def process_available(self, **kw): return SimpleNamespace(credit_exhausted=False, processed=1)
    def request_status(self, rid):
        return {"status": "completed", "result": {"id": "g1", "choices": [{"message": {"content": "hello"}}]}}


class _DelayedSuccessQueue:
    """Queued for the first N process_available calls, then completed."""
    def __init__(self, delay_calls: int = 2):
        self._calls = 0
        self._delay = delay_calls
        self._id = "sync-delayed-1"
    def remaining_capacity(self, now): return 10
    def submit(self, **kw): return SimpleNamespace(request_id=self._id, deduped=False)
    def process_available(self, **kw):
        self._calls += 1
        return SimpleNamespace(credit_exhausted=False, processed=0)
    def request_status(self, rid):
        if self._calls >= self._delay:
            return {"status": "completed", "result": {"id": "g2", "choices": [{"message": {"content": "hello"}}]}}
        return {"status": "queued", "error": None}


class _FailedQueue:
    """Immediately terminal failure."""
    def __init__(self, status: str = "failed"):
        self._status = status
        self._id = "sync-fail-1"
    def remaining_capacity(self, now): return 10
    def submit(self, **kw): return SimpleNamespace(request_id=self._id, deduped=False)
    def process_available(self, **kw): return SimpleNamespace(credit_exhausted=False, processed=0)
    def request_status(self, rid):
        return {"status": self._status, "error": "upstream provider error"}


class _NeverCompleteQueue:
    """Never completes — used to exercise deadline expiry."""
    _id = "sync-timeout-1"
    def remaining_capacity(self, now): return 10
    def submit(self, **kw): return SimpleNamespace(request_id=self._id, deduped=False)
    def process_available(self, **kw): return SimpleNamespace(credit_exhausted=False, processed=0)
    def request_status(self, rid):
        return {"status": "queued", "error": None}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class SyncBoundedCollectTests(unittest.TestCase):

    def test_sync_succeeds_on_first_try(self):
        server, port = _start(_state(_SuccessQueue()))
        try:
            status, body = _post(port, {"model": "chat-free", "messages": []})
            self.assertEqual(status, 200)
            self.assertIn("choices", body)
        finally:
            server.shutdown()

    def test_sync_polls_and_succeeds_within_deadline(self):
        # Queue delays completion for 3 process_available calls.
        # Handler must poll past first call and return 200.
        server, port = _start(_state(_DelayedSuccessQueue(delay_calls=3), deadline=10.0))
        try:
            status, body = _post(port, {"model": "chat-free", "messages": []})
            self.assertEqual(status, 200)
            self.assertIn("choices", body)
        finally:
            server.shutdown()

    def test_stream_request_uses_bounded_collect_and_returns_valid_sse(self):
        server, port = _start(_state(_DelayedSuccessQueue(delay_calls=3), deadline=10.0))
        try:
            status, content_type, body = _post_stream(
                port,
                {"model": "chat-free", "messages": [], "stream": True},
            )
            self.assertEqual(status, 200)
            self.assertEqual(content_type, "text/event-stream")
            self.assertIn('"object": "chat.completion.chunk"', body)
            self.assertIn('"content": "hello"', body)
            self.assertTrue(body.rstrip().endswith("data: [DONE]"))
        finally:
            server.shutdown()

    def test_sync_terminal_failure_returns_502(self):
        server, port = _start(_state(_FailedQueue(status="failed")))
        try:
            status, body = _post(port, {"model": "chat-free", "messages": []})
            self.assertEqual(status, 502)
            self.assertIn("error", body)
        finally:
            server.shutdown()

    def test_sync_needs_review_returns_502(self):
        server, port = _start(_state(_FailedQueue(status="needs_review")))
        try:
            status, body = _post(port, {"model": "chat-free", "messages": []})
            self.assertEqual(status, 502)
        finally:
            server.shutdown()

    def test_sync_deadline_expiry_returns_504_with_request_id(self):
        # Deadline 1 second — item never completes.
        server, port = _start(_state(_NeverCompleteQueue(), deadline=1.0))
        try:
            status, body = _post(port, {"model": "chat-free", "messages": []})
            self.assertEqual(status, 504)
            self.assertIn("deadline exceeded", body.get("error", ""))
            self.assertIn("request_id", body)
        finally:
            server.shutdown()

    def test_sync_deadline_defaults_to_50_seconds(self):
        ps = ProxyState(queue=_SuccessQueue(), provider=object(), token="t")
        self.assertEqual(ps.sync_deadline, 50.0)

    def test_models_json_contains_chat_free_with_verified_chain(self):
        models = json.loads(
            (Path(__file__).resolve().parents[1] / "models.json").read_text()
        )
        self.assertIn("chat-free", models)
        chat_entry = models["chat-free"]
        self.assertIn("openrouter_id", chat_entry)
        leaf_ids = {config["openrouter_id"] for config in models.values()
                    if isinstance(config, dict) and "tiers" in config}
        chain_ids = {chat_entry["openrouter_id"],
                     *[models[alias]["openrouter_id"] for alias in chat_entry["fallbacks"]]}
        self.assertEqual(chain_ids, leaf_ids)


if __name__ == "__main__":
    unittest.main()
