"""Slice 1 reliability tests: result validation, structured retries, and model-chain failover.

Failure signatures are taken from real Demo hourly v2 runs (2026-07-07 → 09):
- HTTP 200 with error envelope: {"error": {"code": 504, "message": "Upstream idle timeout exceeded"}}
- Empty / missing assistant content
- HTTP 400 DEGRADED (non-retryable validation-style failure)
- HTTP 429 with retry_after_seconds (retryable, existing behaviour)
"""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from scripts.openrouter_provider import ProviderError
from scripts.proxy_queue import ProxyQueue


def make_queue(tmp: str, **kwargs) -> ProxyQueue:
    db_path = Path(tmp) / "queue.sqlite3"
    kwargs.setdefault("rpm_limit", 10)
    return ProxyQueue(db_path=db_path, **kwargs)


def submit_chat(queue: ProxyQueue, task_key: str, model: str = "nemotron-free", now: float = 1_000.0):
    return queue.submit(
        job_id="job-1",
        task_key=task_key,
        stage="chat",
        payload={"request": {"model": model, "messages": []}},
        dedupe_key=task_key,
        now=now,
    )


class ResultValidationTests(unittest.TestCase):
    def test_200_with_error_envelope_is_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp, max_provider_retries=1)
            submitted = submit_chat(queue, "t1")

            def envelope_provider(payload, stage):
                return {
                    "id": "gen-x",
                    "error": {"code": 504, "message": "Upstream idle timeout exceeded"},
                }

            queue.process_available(now=1_000.0, provider=envelope_provider)
            queue.process_available(now=1_200.0, provider=envelope_provider)
            status = queue.request_status(submitted.request_id)

            self.assertNotEqual(status["status"], "completed")
            self.assertIn("504", status["error"])

    def test_missing_assistant_content_is_not_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp, max_provider_retries=1)
            submitted = submit_chat(queue, "t1")

            def empty_provider(payload, stage):
                return {"id": "gen-x", "choices": [{"message": {"content": ""}}]}

            queue.process_available(now=1_000.0, provider=empty_provider)
            queue.process_available(now=1_200.0, provider=empty_provider)
            status = queue.request_status(submitted.request_id)

            self.assertNotEqual(status["status"], "completed")
            self.assertIn("content", status["error"].lower())

    def test_valid_response_still_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp)
            submitted = submit_chat(queue, "t1")

            def ok_provider(payload, stage):
                return {"choices": [{"message": {"content": "hello"}}]}

            queue.process_available(now=1_000.0, provider=ok_provider)
            status = queue.request_status(submitted.request_id)

            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["result"]["choices"][0]["message"]["content"], "hello")


class StructuredRetryClassificationTests(unittest.TestCase):
    def test_400_validation_error_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp, max_provider_retries=5)
            submitted = submit_chat(queue, "t1")

            calls = {"count": 0}

            def bad_request_provider(payload, stage):
                calls["count"] += 1
                raise ProviderError(
                    "OpenRouter HTTP 400: DEGRADED function cannot be invoked",
                    retryable=False,
                    status_code=400,
                )

            queue.process_available(now=1_000.0, provider=bad_request_provider)
            status = queue.request_status(submitted.request_id)

            self.assertEqual(status["status"], "failed")
            self.assertEqual(calls["count"], 1)
            self.assertIn("400", status["error"])

    def test_5xx_error_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp, max_provider_retries=3)
            submitted = submit_chat(queue, "t1")

            calls = {"count": 0}

            def flaky_provider(payload, stage):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise ProviderError(
                        "OpenRouter HTTP 503: upstream unavailable",
                        retryable=True,
                        status_code=503,
                    )
                return {"choices": [{"message": {"content": "ok"}}]}

            queue.process_available(now=1_000.0, provider=flaky_provider)
            pending = queue.request_status(submitted.request_id)
            queue.process_available(now=1_100.0, provider=flaky_provider)
            done = queue.request_status(submitted.request_id)

            self.assertEqual(pending["status"], "queued")
            self.assertEqual(done["status"], "completed")


class ModelChainFailoverTests(unittest.TestCase):
    def test_failover_advances_to_fallback_after_per_model_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            def resolver(alias, chain_position):
                chain = {
                    "primary-alias": ["primary-alias", "fallback-alias"],
                }.get(alias, [alias])
                if chain_position >= len(chain):
                    return None
                return chain[chain_position]

            queue = make_queue(
                tmp,
                max_provider_retries=10,
                chain_resolver=resolver,
                max_attempts_per_model=2,
                max_total_attempts=6,
            )
            submitted = submit_chat(queue, "t1", model="primary-alias")

            seen_models: list[str] = []

            def provider(payload, stage):
                model = payload["request"]["model"]
                seen_models.append(model)
                if model == "primary-alias":
                    raise ProviderError(
                        "OpenRouter HTTP 504 envelope",
                        retryable=True,
                        status_code=504,
                    )
                return {"choices": [{"message": {"content": "backup ok"}}]}

            for tick in range(4):
                queue.process_available(now=1_000.0 + tick * 100, provider=provider)

            status = queue.request_status(submitted.request_id)
            self.assertEqual(status["status"], "completed")
            self.assertIn("fallback-alias", seen_models)
            self.assertEqual(seen_models.count("primary-alias"), 2)

    def test_chain_exhausted_marks_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            def resolver(alias, chain_position):
                chain = ["primary-alias", "backup-alias"]
                if chain_position >= len(chain):
                    return None
                return chain[chain_position]

            queue = make_queue(
                tmp,
                max_provider_retries=10,
                chain_resolver=resolver,
                max_attempts_per_model=1,
                max_total_attempts=10,
            )
            submitted = submit_chat(queue, "t1", model="primary-alias")

            def always_fails(payload, stage):
                raise ProviderError(
                    "OpenRouter HTTP 504", retryable=True, status_code=504
                )

            for tick in range(5):
                queue.process_available(now=1_000.0 + tick * 100, provider=always_fails)

            status = queue.request_status(submitted.request_id)
            self.assertEqual(status["status"], "needs_review")
            self.assertIn("chain exhausted", status["error"].lower())

    def test_total_attempt_budget_terminates_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            def resolver(alias, chain_position):
                # Long chain so per-model caps alone wouldn't stop us;
                # total budget must terminate.
                chain = [f"alias-{i}" for i in range(20)]
                if chain_position >= len(chain):
                    return None
                return chain[chain_position]

            queue = make_queue(
                tmp,
                max_provider_retries=100,
                chain_resolver=resolver,
                max_attempts_per_model=1,
                max_total_attempts=3,
            )
            submitted = submit_chat(queue, "t1", model="primary-alias")

            calls = {"count": 0}

            def always_fails(payload, stage):
                calls["count"] += 1
                raise ProviderError(
                    "OpenRouter HTTP 504", retryable=True, status_code=504
                )

            for tick in range(10):
                queue.process_available(now=1_000.0 + tick * 100, provider=always_fails)

            status = queue.request_status(submitted.request_id)
            self.assertEqual(status["status"], "needs_review")
            self.assertEqual(calls["count"], 3)
            self.assertIn("attempt budget", status["error"].lower())


class LegacyRateLimitStillRetries(unittest.TestCase):
    def test_legacy_runtime_error_with_429_still_retryable(self):
        """Back-compat: existing OpenRouterProvider raises RuntimeError. Must still classify."""
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp, max_provider_retries=3)
            submitted = submit_chat(queue, "t1")

            calls = {"count": 0}

            def flaky_provider(payload, stage):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise RuntimeError('OpenRouter HTTP 429: {"retry_after_seconds": 5}')
                return {"choices": [{"message": {"content": "ok"}}]}

            queue.process_available(now=1_000.0, provider=flaky_provider)
            queue.process_available(now=1_100.0, provider=flaky_provider)
            status = queue.request_status(submitted.request_id)

            self.assertEqual(status["status"], "completed")


class MixedImportProviderErrorTests(unittest.TestCase):
    def test_retryable_provider_error_from_alt_module_path_is_still_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = make_queue(tmp, max_provider_retries=3)
            submitted = submit_chat(queue, "t1")

            spec = importlib.util.spec_from_file_location(
                "alt_openrouter_provider",
                Path(__file__).resolve().parents[1] / "scripts/openrouter_provider.py",
            )
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            alt_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(alt_module)
            AltProviderError = alt_module.ProviderError

            calls = {"count": 0}

            def flaky_provider(payload, stage):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise AltProviderError(
                        "OpenRouter HTTP 503: upstream unavailable",
                        retryable=True,
                        status_code=503,
                    )
                return {"choices": [{"message": {"content": "ok"}}]}

            queue.process_available(now=1_000.0, provider=flaky_provider)
            pending = queue.request_status(submitted.request_id)
            queue.process_available(now=1_100.0, provider=flaky_provider)
            done = queue.request_status(submitted.request_id)

            self.assertEqual(pending["status"], "queued")
            self.assertEqual(done["status"], "completed")


if __name__ == "__main__":
    unittest.main()
