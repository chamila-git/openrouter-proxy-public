"""Slice 3a: account-scoped rate limits."""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from rate_budget import AccountBudget, BudgetStore
from openrouter_provider import OpenRouterProvider


class TestAccountBudgetAuthKey(unittest.TestCase):
    def test_rpm_cap_from_10s_interval(self):
        store = BudgetStore()
        store.sync_from_auth_key({"rate_limit": {"requests": 20, "interval": "10s"}})
        self.assertEqual(store.snapshot().rpm_cap, 120)

    def test_rpm_cap_from_per_minute_interval(self):
        store = BudgetStore()
        store.sync_from_auth_key({"rate_limit": {"requests": 60, "interval": "1m"}})
        self.assertEqual(store.snapshot().rpm_cap, 60)

    def test_rpm_cap_unchanged_when_missing(self):
        store = BudgetStore(rpm_cap=18)
        store.sync_from_auth_key({})
        self.assertEqual(store.snapshot().rpm_cap, 18)

    def test_credit_limit_and_usage_parsed(self):
        store = BudgetStore()
        store.sync_from_auth_key({"limit": 10.0, "usage": 8.0, "limit_remaining": 2.0})
        snap = store.snapshot()
        self.assertEqual(snap.credit_limit, 10.0)
        self.assertAlmostEqual(snap.credit_used, 8.0)

    def test_usage_windows_and_reset_parsed(self):
        store = BudgetStore()
        store.sync_from_auth_key({
            "usage_daily": 1.25,
            "usage_weekly": 2.5,
            "usage_monthly": 5.0,
            "byok_usage_daily": 0.5,
            "limit_reset": "2026-07-11T00:00:00Z",
        })
        snap = store.snapshot()
        self.assertEqual(snap.usage_daily, 1.25)
        self.assertEqual(snap.usage_weekly, 2.5)
        self.assertEqual(snap.usage_monthly, 5.0)
        self.assertEqual(snap.byok_usage_daily, 0.5)
        self.assertEqual(snap.limit_reset, "2026-07-11T00:00:00Z")

    def test_credit_exhausted_when_over_limit(self):
        store = BudgetStore()
        store.sync_from_auth_key({"limit": 5.0, "usage": 5.0})
        self.assertTrue(store.snapshot().is_credit_exhausted())

    def test_credit_not_exhausted_when_no_limit(self):
        store = BudgetStore()
        store.sync_from_auth_key({"limit": None})
        self.assertFalse(store.snapshot().is_credit_exhausted())

    def test_limit_remaining_used_as_secondary_source(self):
        store = BudgetStore()
        store.sync_from_auth_key({"limit": 10.0, "limit_remaining": 0.0})
        self.assertTrue(store.snapshot().is_credit_exhausted())


class TestAccountBudgetHeaders(unittest.TestCase):
    def test_rpm_remaining_from_header(self):
        store = BudgetStore()
        store.sync_from_response_headers({"X-RateLimit-Remaining-Requests": "5"})
        self.assertEqual(store.snapshot().rpm_remaining, 5)

    def test_rpm_limit_from_header(self):
        store = BudgetStore(rpm_cap=18)
        store.sync_from_response_headers({"X-RateLimit-Limit-Requests": "200"})
        self.assertEqual(store.snapshot().rpm_cap, 200)

    def test_generic_rpm_headers_supported(self):
        store = BudgetStore(rpm_cap=18)
        store.sync_from_response_headers({
            "X-RateLimit-Limit": "90",
            "X-RateLimit-Remaining": "12",
        })
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 90)
        self.assertEqual(snap.rpm_remaining, 12)

    def test_unknown_headers_ignored(self):
        store = BudgetStore(rpm_cap=18)
        store.sync_from_response_headers({"X-Other-Header": "99"})
        self.assertEqual(store.snapshot().rpm_cap, 18)


class TestAccountBudgetQueue(unittest.TestCase):
    def _make_queue(self, budget_store):
        from proxy_queue import ProxyQueue
        from pathlib import Path
        import tempfile
        db = Path(tempfile.mktemp(suffix=".sqlite3"))
        return ProxyQueue(db_path=db, rpm_limit=100, account_budget=budget_store)

    def test_dispatch_blocked_when_credit_exhausted(self):
        store = BudgetStore()
        store.sync_from_auth_key({"limit": 1.0, "usage": 1.0})
        q = self._make_queue(store)
        q.submit("job1", "task1", "classify", {"request": {"model": "test"}})
        result = q.process_available(provider=MagicMock())
        self.assertEqual(result.processed, 0)
        self.assertTrue(result.credit_exhausted)

    def test_dispatch_proceeds_when_credits_available(self):
        store = BudgetStore()
        store.sync_from_auth_key({"limit": 10.0, "usage": 1.0})
        q = self._make_queue(store)
        q.submit("job1", "task1", "classify", {"request": {"model": "test"}})
        mock_provider = MagicMock(return_value={"choices": [{"message": {"content": "ok"}}]})
        result = q.process_available(provider=mock_provider)
        self.assertEqual(result.processed, 1)
        self.assertFalse(result.credit_exhausted)

    def test_dispatch_proceeds_when_no_credit_limit(self):
        store = BudgetStore()
        q = self._make_queue(store)
        q.submit("job1", "task1", "classify", {"request": {"model": "test"}})
        mock_provider = MagicMock(return_value={"choices": [{"message": {"content": "ok"}}]})
        result = q.process_available(provider=mock_provider)
        self.assertEqual(result.processed, 1)


class TestBudgetToDict(unittest.TestCase):
    def test_to_dict_keys(self):
        store = BudgetStore(rpm_cap=60)
        store.sync_from_auth_key({"limit": 10.0, "usage": 3.0})
        d = store.to_dict()
        self.assertIn("rpm_cap", d)
        self.assertIn("credit_limit", d)
        self.assertIn("credit_used", d)
        self.assertIn("usage_daily", d)
        self.assertIn("limit_reset", d)
        self.assertIn("credits_remaining", d)
        self.assertIn("is_credit_exhausted", d)


class TestAccountInfoPath(unittest.TestCase):
    @patch("urllib.request.urlopen")
    def test_account_info_uses_single_api_prefix(self, mock_urlopen):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"data": {}}).encode()
        mock_urlopen.return_value = response

        provider = OpenRouterProvider(api_key="test-key")
        provider.get_account_info()

        request = mock_urlopen.call_args[0][0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/auth/key")


if __name__ == "__main__":
    unittest.main()
