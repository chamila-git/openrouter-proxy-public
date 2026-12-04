import tempfile
import unittest
from pathlib import Path

from scripts.proxy_queue import ProxyQueue


class ProxyQueueTests(unittest.TestCase):
    def test_worker_respects_requests_per_minute_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite3"
            queue = ProxyQueue(db_path=db_path, rpm_limit=3)
            now = 1_000.0

            for index in range(5):
                queue.submit(
                    job_id="job-1",
                    task_key=f"task-{index}",
                    stage="classify",
                    payload={"index": index},
                    dedupe_key=f"classify-{index}",
                    now=now,
                )

            first = queue.process_available(now=now)
            second = queue.process_available(now=now + 30)
            third = queue.process_available(now=now + 61)

            self.assertEqual(first.processed, 3)
            self.assertEqual(second.processed, 0)
            self.assertEqual(third.processed, 2)
            self.assertEqual(queue.summary("job-1")["completed"], 5)

    def test_worker_can_use_real_provider_interface(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite3"
            queue = ProxyQueue(db_path=db_path, rpm_limit=3)

            queue.submit(
                job_id="job-1",
                task_key="task-1",
                stage="chat",
                payload={"request": {"model": "nemotron-free", "messages": []}},
                dedupe_key="task-1",
            )
            processed = queue.process_available(
                provider=lambda payload, stage: {
                    "stage": stage,
                    "model": payload["request"]["model"],
                    "choices": [{"message": {"content": "OK"}}],
                }
            )

            status = queue.request_status(queue.job_results("job-1")[0]["request_id"])
            self.assertEqual(processed.processed, 1)
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["result"]["choices"][0]["message"]["content"], "OK")

    def test_dedupe_returns_existing_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite3"
            queue = ProxyQueue(db_path=db_path, rpm_limit=10)

            first = queue.submit(
                job_id="job-1",
                task_key="same",
                stage="classify",
                payload={"value": 1},
                dedupe_key="same-prompt",
            )
            second = queue.submit(
                job_id="job-1",
                task_key="same-again",
                stage="classify",
                payload={"value": 1},
                dedupe_key="same-prompt",
            )

            self.assertEqual(first.request_id, second.request_id)
            self.assertFalse(first.deduped)
            self.assertTrue(second.deduped)
            self.assertEqual(queue.summary("job-1")["queued"], 1)

    def test_provider_rate_limit_requeues_with_backoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "queue.sqlite3"
            queue = ProxyQueue(db_path=db_path, rpm_limit=3, max_provider_retries=2)
            now = 1_000.0

            submitted = queue.submit(
                job_id="job-1",
                task_key="task-1",
                stage="chat",
                payload={"request": {"model": "summariser-free", "messages": []}},
                dedupe_key="task-1",
                now=now,
            )

            calls = {"count": 0}

            def flaky_provider(payload, stage):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise RuntimeError('OpenRouter HTTP 429: {"retry_after_seconds": 5}')
                return {"choices": [{"message": {"content": "OK"}}]}

            first = queue.process_available(now=now, provider=flaky_provider)
            pending = queue.request_status(submitted.request_id)
            too_soon = queue.process_available(now=now + 2, provider=flaky_provider)
            retry = queue.process_available(now=now + 8, provider=flaky_provider)
            done = queue.request_status(submitted.request_id)

            self.assertEqual(first.processed, 1)
            self.assertEqual(pending["status"], "queued")
            self.assertEqual(pending["attempts"], 1)
            self.assertEqual(too_soon.processed, 0)
            self.assertEqual(retry.processed, 1)
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["result"]["choices"][0]["message"]["content"], "OK")


if __name__ == "__main__":
    unittest.main()
