"""Contract tests: /live/chat/completions and /batch/chat/completions aliases."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from scripts.proxy_queue import ProxyQueue
from scripts.server import ProxyState, make_handler


def _make_server(tmp: str, provider_fn=None):
    """Start a test server; returns (httpd, state, url, stop_fn)."""
    db_path = Path(tmp) / "test.sqlite3"
    queue = ProxyQueue(db_path=db_path, rpm_limit=20)
    state = ProxyState(
        queue=queue,
        provider=provider_fn,
        token="test-token",
    )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def stop():
        httpd.shutdown()

    return httpd, state, f"http://127.0.0.1:{port}", stop


def _get(url: str, token: str = "test-token") -> tuple[int, dict]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _post(url: str, body: dict, token: str = "test-token") -> tuple[int, dict]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


class BatchAliasTests(unittest.TestCase):
    """Test that /batch/chat/completions behaves identically to /queue/chat/completions."""

    def test_batch_returns_202_with_request_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, url, stop = _make_server(tmp)
            try:
                status, body = _post(f"{url}/batch/chat/completions", {
                    "request": {"model": "chat-free", "messages": []},
                    "job_id": "test-job",
                    "task_key": "task-1",
                })
                self.assertEqual(status, 202)
                self.assertIn("request_id", body)
                self.assertIn("status_url", body)
            finally:
                stop()

    def test_queue_alias_returns_202_with_request_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, url, stop = _make_server(tmp)
            try:
                status, body = _post(f"{url}/queue/chat/completions", {
                    "request": {"model": "chat-free", "messages": []},
                    "job_id": "test-job",
                    "task_key": "task-2",
                })
                self.assertEqual(status, 202)
                self.assertIn("request_id", body)
            finally:
                stop()

    def test_batch_and_queue_return_identical_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, url, stop = _make_server(tmp)
            try:
                _, batch_body = _post(f"{url}/batch/chat/completions", {
                    "request": {"model": "chat-free", "messages": []},
                    "job_id": "test-job",
                    "task_key": "task-alias-1",
                })
                _, queue_body = _post(f"{url}/queue/chat/completions", {
                    "request": {"model": "chat-free", "messages": []},
                    "job_id": "test-job",
                    "task_key": "task-alias-2",
                })
                self.assertEqual(set(batch_body.keys()), set(queue_body.keys()))
            finally:
                stop()

    def test_batch_rejects_unauthorised(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, url, stop = _make_server(tmp)
            try:
                status, _ = _post(
                    f"{url}/batch/chat/completions",
                    {"request": {"model": "chat-free", "messages": []}},
                    token="wrong-token",
                )
                self.assertEqual(status, 401)
            finally:
                stop()

    def test_batch_deduplication_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, url, stop = _make_server(tmp)
            try:
                _, r1 = _post(f"{url}/batch/chat/completions", {
                    "request": {"model": "chat-free", "messages": []},
                    "job_id": "j1",
                    "task_key": "dedup-key",
                    "dedupe_key": "my-dedup",
                })
                _, r2 = _post(f"{url}/batch/chat/completions", {
                    "request": {"model": "chat-free", "messages": []},
                    "job_id": "j1",
                    "task_key": "dedup-key",
                    "dedupe_key": "my-dedup",
                })
                self.assertEqual(r1["request_id"], r2["request_id"])
                self.assertTrue(r2["deduped"])
            finally:
                stop()


class LiveAliasTests(unittest.TestCase):
    """Test that /live/chat/completions behaves identically to /v1/chat/completions."""

    def _make_ok_provider(self):
        def provider(payload, stage):
            return {"choices": [{"message": {"content": "hello", "role": "assistant"}, "finish_reason": "stop"}]}
        return provider

    def test_live_returns_200_on_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, state, url, stop = _make_server(tmp, provider_fn=self._make_ok_provider())
            state.sync_deadline = 5.0
            try:
                status, body = _post(f"{url}/live/chat/completions", {
                    "model": "chat-free",
                    "messages": [{"role": "user", "content": "hi"}],
                })
                self.assertEqual(status, 200)
                self.assertIn("choices", body)
            finally:
                stop()

    def test_v1_and_live_return_same_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, state, url, stop = _make_server(tmp, provider_fn=self._make_ok_provider())
            state.sync_deadline = 5.0
            try:
                _, live_body = _post(f"{url}/live/chat/completions", {
                    "model": "chat-free",
                    "messages": [{"role": "user", "content": "hi"}],
                })
                _, v1_body = _post(f"{url}/v1/chat/completions", {
                    "model": "chat-free",
                    "messages": [{"role": "user", "content": "hi2"}],
                })
                self.assertEqual(set(live_body.keys()), set(v1_body.keys()))
            finally:
                stop()

    def test_live_rejects_unauthorised(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, state, url, stop = _make_server(tmp, provider_fn=self._make_ok_provider())
            state.sync_deadline = 5.0
            try:
                status, _ = _post(
                    f"{url}/live/chat/completions",
                    {"model": "chat-free", "messages": []},
                    token="bad",
                )
                self.assertEqual(status, 401)
            finally:
                stop()

    def test_live_returns_429_when_queue_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite3"
            queue = ProxyQueue(db_path=db_path, rpm_limit=0)  # artificially full
            state = ProxyState(queue=queue, provider=None, token="test-token")
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                status, body = _post(f"http://127.0.0.1:{port}/live/chat/completions", {
                    "model": "chat-free", "messages": [],
                })
                self.assertEqual(status, 429)
            finally:
                httpd.shutdown()

    def test_existing_chat_completions_route_unchanged(self):
        """Verify /chat/completions still works (backwards compat)."""
        with tempfile.TemporaryDirectory() as tmp:
            _, state, url, stop = _make_server(tmp, provider_fn=self._make_ok_provider())
            state.sync_deadline = 5.0
            try:
                status, body = _post(f"{url}/chat/completions", {
                    "model": "chat-free",
                    "messages": [{"role": "user", "content": "hi"}],
                })
                self.assertEqual(status, 200)
            finally:
                stop()


if __name__ == "__main__":
    unittest.main()
