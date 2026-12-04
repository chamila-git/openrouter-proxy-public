"""Slice 3b: continuous model ranking."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from model_ranker import ModelRanker


def _ranker():
    db = Path(tempfile.mktemp(suffix=".sqlite3"))
    return ModelRanker(db_path=db)


class TestDefaultScore(unittest.TestCase):
    def test_unseen_model_gets_neutral_score(self):
        r = _ranker()
        score = r.score("nemotron-free")
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_two_unseen_models_equal(self):
        r = _ranker()
        self.assertAlmostEqual(r.score("model-a"), r.score("model-b"))


class TestSuccessTracking(unittest.TestCase):
    def test_success_raises_score_above_default(self):
        r = _ranker()
        default = r.score("nemotron-free")
        r.record_success("nemotron-free", latency_ms=300.0)
        self.assertGreater(r.score("nemotron-free"), default)

    def test_repeated_successes_approach_1(self):
        r = _ranker()
        for _ in range(20):
            r.record_success("nemotron-free", latency_ms=200.0)
        self.assertGreater(r.score("nemotron-free"), 0.85)


class TestFailureTracking(unittest.TestCase):
    def test_failures_lower_score(self):
        r = _ranker()
        default = r.score("flaky-model")
        for _ in range(5):
            r.record_failure("flaky-model", failure_class="server_error")
        self.assertLess(r.score("flaky-model"), default)

    def test_failure_classes_stored(self):
        r = _ranker()
        r.record_failure("m", failure_class="rate_limited")
        r.record_failure("m", failure_class="timeout")
        r.record_failure("m", failure_class="server_error")
        stats = r.stats("m")
        self.assertEqual(stats["failures_rate_limited"], 1)
        self.assertEqual(stats["failures_timeout"], 1)
        self.assertEqual(stats["failures_server_error"], 1)

    def test_mixed_successes_and_failures(self):
        r = _ranker()
        for _ in range(3):
            r.record_success("m", latency_ms=500.0)
        for _ in range(7):
            r.record_failure("m", failure_class="server_error")
        score = r.score("m")
        self.assertLess(score, 0.5)


class TestChainSorting(unittest.TestCase):
    def test_reliable_model_sorts_first(self):
        r = _ranker()
        for _ in range(10):
            r.record_success("good-model", latency_ms=100.0)
        for _ in range(10):
            r.record_failure("bad-model", failure_class="server_error")
        chain = ["bad-model", "good-model"]
        sorted_chain = r.sorted_aliases(chain)
        self.assertEqual(sorted_chain[0], "good-model")

    def test_unseen_models_preserve_original_order(self):
        r = _ranker()
        chain = ["a", "b", "c"]
        sorted_chain = r.sorted_aliases(chain)
        self.assertEqual(sorted_chain, chain)

    def test_sorted_chain_length_unchanged(self):
        r = _ranker()
        chain = ["x", "y", "z"]
        self.assertEqual(len(r.sorted_aliases(chain)), 3)


class TestAllStats(unittest.TestCase):
    def test_all_stats_returns_tracked_models(self):
        r = _ranker()
        r.record_success("alpha", latency_ms=100.0)
        r.record_failure("beta", failure_class="timeout")
        all_stats = r.all_stats()
        aliases = {s["alias"] for s in all_stats}
        self.assertIn("alpha", aliases)
        self.assertIn("beta", aliases)

    def test_all_stats_includes_score(self):
        r = _ranker()
        r.record_success("m", latency_ms=200.0)
        stats = r.all_stats()
        entry = next(s for s in stats if s["alias"] == "m")
        self.assertIn("score", entry)
        self.assertIn("attempts", entry)
        self.assertIn("successes", entry)
        self.assertIn("avg_latency_ms", entry)


class TestQueueIntegration(unittest.TestCase):
    def _make_queue(self, ranker):
        from proxy_queue import ProxyQueue
        db = Path(tempfile.mktemp(suffix=".sqlite3"))
        return ProxyQueue(db_path=db, rpm_limit=100, model_ranker=ranker)

    def test_successful_dispatch_records_success(self):
        r = _ranker()
        q = self._make_queue(r)
        q.submit("j1", "t1", "classify", {"request": {"model": "nemotron-free"}})
        mock_provider = MagicMock(return_value={"choices": [{"message": {"content": "ok"}}]})
        q.process_available(provider=mock_provider)
        stats = r.stats("nemotron-free")
        self.assertEqual(stats["successes"], 1)

    def test_failed_dispatch_records_failure(self):
        from openrouter_provider import ProviderError
        r = _ranker()
        q = self._make_queue(r)
        q.submit("j1", "t1", "classify", {"request": {"model": "nemotron-free"}})

        def fail_provider(payload, stage):
            raise ProviderError("upstream error", retryable=False)

        q.process_available(provider=fail_provider)
        stats = r.stats("nemotron-free")
        self.assertEqual(stats["attempts"], 1)
        self.assertEqual(stats["successes"], 0)


if __name__ == "__main__":
    unittest.main()
