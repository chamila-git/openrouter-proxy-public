"""Tests for TraceRecorder: schema, cursor polling, purge, and persistence."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from scripts.trace_recorder import TraceRecorder
from scripts.proxy_queue import ProxyQueue
from scripts.server import ProxyState, make_handler


class TraceRecorderSchemaTests(unittest.TestCase):
    def test_record_returns_sequence_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            seq = tr.record("req_1", "intake", "accepted", "request accepted")
            self.assertEqual(seq, 0)

    def test_sequence_is_monotonically_increasing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            seqs = [tr.record("req_1", "intake", "accepted", "msg") for _ in range(5)]
            self.assertEqual(seqs, list(range(5)))

    def test_different_requests_have_independent_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "intake", "accepted", "msg")
            tr.record("req_1", "queue", "queued", "msg2")
            tr.record("req_2", "intake", "accepted", "msg")
            events1 = tr.get_events("req_1")
            events2 = tr.get_events("req_2")
            self.assertEqual([e["sequence"] for e in events1], [0, 1])
            self.assertEqual([e["sequence"] for e in events2], [0])

    def test_get_events_returns_all_for_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "intake", "accepted", "accepted")
            tr.record("req_1", "queue", "queued", "queued")
            tr.record("req_1", "provider", "completed", "done")
            events = tr.get_events("req_1")
            self.assertEqual(len(events), 3)
            types = [e["event_type"] for e in events]
            self.assertEqual(types, ["accepted", "queued", "completed"])

    def test_get_events_after_cursor_filters_correctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            for i in range(5):
                tr.record("req_1", "intake", f"event_{i}", f"msg {i}")
            events = tr.get_events("req_1", after=2)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["sequence"], 3)
            self.assertEqual(events[1]["sequence"], 4)

    def test_get_events_after_minus1_returns_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "intake", "accepted", "msg")
            tr.record("req_1", "queue", "queued", "msg2")
            events = tr.get_events("req_1", after=-1)
            self.assertEqual(len(events), 2)

    def test_event_has_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "router", "model_selected", "selected chat-free", details={"alias": "chat-free"})
            event = tr.get_events("req_1")[0]
            self.assertIn("id", event)
            self.assertIn("request_id", event)
            self.assertIn("sequence", event)
            self.assertIn("ts", event)
            self.assertIn("module", event)
            self.assertIn("event_type", event)
            self.assertIn("message", event)
            self.assertIn("details", event)

    def test_details_is_parsed_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "router", "model_selected", "selected", details={"alias": "chat-free", "rank": 0.9})
            event = tr.get_events("req_1")[0]
            self.assertIsInstance(event["details"], dict)
            self.assertEqual(event["details"]["alias"], "chat-free")

    def test_no_details_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "intake", "accepted", "msg")
            event = tr.get_events("req_1")[0]
            self.assertIsNone(event["details"])

    def test_purge_for_request_removes_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            tr.record("req_1", "intake", "accepted", "msg")
            tr.record("req_1", "queue", "queued", "msg2")
            tr.record("req_2", "intake", "accepted", "msg")
            deleted = tr.purge_for_request("req_1")
            self.assertEqual(deleted, 2)
            self.assertEqual(tr.get_events("req_1"), [])
            self.assertEqual(len(tr.get_events("req_2")), 1)

    def test_get_events_unknown_request_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            events = tr.get_events("nonexistent")
            self.assertEqual(events, [])

    def test_timestamp_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            before = time.time()
            tr.record("req_1", "intake", "accepted", "msg")
            after = time.time()
            event = tr.get_events("req_1")[0]
            self.assertGreaterEqual(event["ts"], before)
            self.assertLessEqual(event["ts"], after)

    def test_thread_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = TraceRecorder(Path(tmp) / "db.sqlite3")
            errors = []

            def write_events():
                try:
                    for i in range(10):
                        tr.record("req_thread", "intake", "accepted", f"msg {i}")
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=write_events) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            events = tr.get_events("req_thread")
            self.assertEqual(len(events), 50)


class TraceHTTPEndpointTests(unittest.TestCase):
    """Test GET /queue/trace/<request_id> endpoint."""

    def _make_server(self, tmp: str):
        db_path = Path(tmp) / "test.sqlite3"
        queue = ProxyQueue(db_path=db_path, rpm_limit=20)
        tr = TraceRecorder(db_path)
        state = ProxyState(queue=queue, provider=None, token="test-token", tracer=tr)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        return httpd, tr, f"http://127.0.0.1:{port}"

    def _get(self, url: str, token: str = "test-token") -> tuple[int, dict]:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_trace_endpoint_returns_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            httpd, tr, base_url = self._make_server(tmp)
            try:
                tr.record("req_1", "intake", "accepted", "test event")
                status, body = self._get(f"{base_url}/queue/trace/req_1")
                self.assertEqual(status, 200)
                self.assertEqual(body["request_id"], "req_1")
                self.assertEqual(len(body["events"]), 1)
            finally:
                httpd.shutdown()

    def test_trace_endpoint_after_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            httpd, tr, base_url = self._make_server(tmp)
            try:
                for i in range(5):
                    tr.record("req_1", "intake", f"event_{i}", f"msg {i}")
                status, body = self._get(f"{base_url}/queue/trace/req_1?after=2")
                self.assertEqual(status, 200)
                self.assertEqual(len(body["events"]), 2)
                self.assertEqual(body["events"][0]["sequence"], 3)
            finally:
                httpd.shutdown()

    def test_trace_endpoint_requires_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            httpd, tr, base_url = self._make_server(tmp)
            try:
                status, _ = self._get(f"{base_url}/queue/trace/req_1", token="wrong")
                self.assertEqual(status, 401)
            finally:
                httpd.shutdown()

    def test_trace_endpoint_empty_for_unknown_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            httpd, tr, base_url = self._make_server(tmp)
            try:
                status, body = self._get(f"{base_url}/queue/trace/nonexistent")
                self.assertEqual(status, 200)
                self.assertEqual(body["events"], [])
            finally:
                httpd.shutdown()

    def test_trace_endpoint_disabled_when_no_tracer(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.sqlite3"
            queue = ProxyQueue(db_path=db_path, rpm_limit=20)
            state = ProxyState(queue=queue, provider=None, token="test-token")  # no tracer
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                status, _ = self._get(f"http://127.0.0.1:{port}/queue/trace/req_1")
                self.assertEqual(status, 404)
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
