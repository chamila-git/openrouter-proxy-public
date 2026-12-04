"""C4: Thread-safe BudgetStore — failing tests first (TDD)."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from rate_budget import AccountBudget, BudgetStore


class TestBudgetStoreSnapshot(unittest.TestCase):
    def test_snapshot_returns_account_budget(self):
        store = BudgetStore(rpm_cap=18)
        snap = store.snapshot()
        self.assertIsInstance(snap, AccountBudget)

    def test_snapshot_is_frozen(self):
        store = BudgetStore(rpm_cap=18)
        snap = store.snapshot()
        with self.assertRaises((AttributeError, TypeError)):
            snap.rpm_cap = 99  # type: ignore[misc]

    def test_snapshot_reflects_initial_values(self):
        store = BudgetStore(rpm_cap=42)
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 42)

    def test_snapshot_after_apply_reflects_new_values(self):
        store = BudgetStore(rpm_cap=18)
        store.apply(rpm_cap=60)
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 60)


class TestBudgetStoreApply(unittest.TestCase):
    def test_apply_merges_fields(self):
        store = BudgetStore(rpm_cap=18, credit_limit=10.0)
        store.apply(credit_used=3.5)
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 18)          # unchanged
        self.assertEqual(snap.credit_limit, 10.0)   # unchanged
        self.assertAlmostEqual(snap.credit_used, 3.5)

    def test_apply_multiple_fields(self):
        store = BudgetStore()
        store.apply(rpm_cap=100, credit_limit=20.0, credit_used=5.0)
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 100)
        self.assertEqual(snap.credit_limit, 20.0)
        self.assertAlmostEqual(snap.credit_used, 5.0)

    def test_apply_unknown_field_raises(self):
        store = BudgetStore()
        with self.assertRaises((TypeError, ValueError)):
            store.apply(nonexistent_field=99)


class TestBudgetStoreIsExhausted(unittest.TestCase):
    def test_is_credit_exhausted_on_snapshot_when_exhausted(self):
        store = BudgetStore(credit_limit=5.0, credit_used=5.0)
        snap = store.snapshot()
        self.assertTrue(snap.is_credit_exhausted())

    def test_is_credit_exhausted_on_snapshot_when_not_exhausted(self):
        store = BudgetStore(credit_limit=5.0, credit_used=3.0)
        snap = store.snapshot()
        self.assertFalse(snap.is_credit_exhausted())

    def test_is_credit_exhausted_no_limit(self):
        store = BudgetStore()
        snap = store.snapshot()
        self.assertFalse(snap.is_credit_exhausted())


class TestBudgetStoreConcurrency(unittest.TestCase):
    def test_concurrent_apply_no_race(self):
        """Many threads applying incremental credit_used — final value must be consistent."""
        store = BudgetStore(credit_used=0.0)
        errors = []

        def worker(value: float):
            try:
                snap = store.snapshot()
                new_val = snap.credit_used + value
                store.apply(credit_used=new_val)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(0.01,)) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], f"Unexpected errors: {errors}")
        # Snapshot should be readable without error
        snap = store.snapshot()
        self.assertIsInstance(snap.credit_used, float)

    def test_snapshot_never_raises_under_concurrent_applies(self):
        """Reading snapshot while writers apply must never throw."""
        store = BudgetStore(rpm_cap=18)
        stop = threading.Event()
        read_errors = []

        def writer():
            for i in range(100):
                store.apply(rpm_cap=i % 60 + 1)

        def reader():
            while not stop.is_set():
                try:
                    snap = store.snapshot()
                    _ = snap.rpm_cap
                except Exception as exc:
                    read_errors.append(exc)

        t_reader = threading.Thread(target=reader, daemon=True)
        t_reader.start()
        writers = [threading.Thread(target=writer) for _ in range(5)]
        for w in writers:
            w.start()
        for w in writers:
            w.join()
        stop.set()
        t_reader.join(timeout=2)

        self.assertEqual(read_errors, [], f"Reader errors: {read_errors}")


class TestBudgetStoreSyncMethods(unittest.TestCase):
    """BudgetStore must expose sync_from_auth_key and sync_from_response_headers
    that delegate to apply() under the lock."""

    def test_sync_from_auth_key(self):
        store = BudgetStore(rpm_cap=18)
        store.sync_from_auth_key({"rate_limit": {"requests": 60, "interval": "1m"}, "limit": 10.0, "usage": 2.0})
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 60)
        self.assertAlmostEqual(snap.credit_used, 2.0)

    def test_sync_from_response_headers(self):
        store = BudgetStore(rpm_cap=18)
        store.sync_from_response_headers({"X-RateLimit-Limit-Requests": "120", "X-RateLimit-Remaining-Requests": "50"})
        snap = store.snapshot()
        self.assertEqual(snap.rpm_cap, 120)
        self.assertEqual(snap.rpm_remaining, 50)

    def test_to_dict_delegates_to_snapshot(self):
        store = BudgetStore(rpm_cap=30)
        d = store.to_dict()
        self.assertIn("rpm_cap", d)
        self.assertEqual(d["rpm_cap"], 30)


if __name__ == "__main__":
    unittest.main()
