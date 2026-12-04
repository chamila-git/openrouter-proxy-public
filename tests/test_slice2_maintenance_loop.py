"""Tests for MaintenanceLoop — C2 refactor."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from maintenance_loop import MaintenanceLoop


class TestMaintenanceLoopRegistration(unittest.TestCase):
    """Tasks can be registered and are individually callable."""

    def test_register_and_call_budget_task(self):
        loop = MaintenanceLoop()
        calls = []
        loop.register("budget_refresh", lambda: calls.append("budget"), interval_seconds=300)
        loop.run_task("budget_refresh")
        self.assertEqual(calls, ["budget"])

    def test_register_and_call_purge_task(self):
        loop = MaintenanceLoop()
        calls = []
        loop.register("purge", lambda: calls.append("purge"), interval_seconds=86400)
        loop.run_task("purge")
        self.assertEqual(calls, ["purge"])

    def test_register_and_call_dead_letter_task(self):
        loop = MaintenanceLoop()
        calls = []
        loop.register("dead_letter", lambda: calls.append("dead_letter"), interval_seconds=10)
        loop.run_task("dead_letter")
        self.assertEqual(calls, ["dead_letter"])

    def test_unknown_task_raises(self):
        loop = MaintenanceLoop()
        with self.assertRaises(KeyError):
            loop.run_task("nonexistent")

    def test_adding_task_is_one_liner(self):
        """Registering a new task requires only one call."""
        loop = MaintenanceLoop()
        sentinel = []
        loop.register("my_task", lambda: sentinel.append(1), interval_seconds=60)
        loop.run_task("my_task")
        self.assertEqual(sentinel, [1])


class TestMaintenanceLoopFakeClock(unittest.TestCase):
    """Tasks fire at configured intervals using a fake clock."""

    def _make_loop_with_fake_time(self):
        """Returns (loop, fake_now_list) — mutate fake_now_list[0] to advance time."""
        fake_now = [1000.0]
        loop = MaintenanceLoop(now_fn=lambda: fake_now[0])
        return loop, fake_now

    def test_task_fires_when_interval_elapsed(self):
        loop, fake_now = self._make_loop_with_fake_time()
        calls = []
        loop.register("budget", lambda: calls.append(1), interval_seconds=300)

        # Tick at t=1000 — not due yet (last=0, interval=300, but 1000>=300 so fires once)
        loop.tick()
        self.assertEqual(len(calls), 1)

        # Immediately tick again — not yet 300s later, should NOT fire again
        loop.tick()
        self.assertEqual(len(calls), 1)

        # Advance time by 300s
        fake_now[0] += 300
        loop.tick()
        self.assertEqual(len(calls), 2)

    def test_multiple_tasks_fire_independently(self):
        loop, fake_now = self._make_loop_with_fake_time()
        budget_calls = []
        purge_calls = []
        # Use small intervals so both fire at t=1000 with last=0
        loop.register("budget", lambda: budget_calls.append(1), interval_seconds=300)
        loop.register("purge", lambda: purge_calls.append(1), interval_seconds=500)

        # t=1000: 1000 >= 300 and 1000 >= 500 → both fire
        loop.tick()
        self.assertEqual(len(budget_calls), 1)
        self.assertEqual(len(purge_calls), 1)

        # Advance 300s to t=1300 — budget due (300s elapsed), purge not (only 300s < 500s)
        fake_now[0] += 300
        loop.tick()
        self.assertEqual(len(budget_calls), 2)
        self.assertEqual(len(purge_calls), 1)

    def test_task_not_fired_before_interval(self):
        loop, fake_now = self._make_loop_with_fake_time()
        # Start at t=0 so initial tick is not due
        fake_now[0] = 0.0
        calls = []
        loop.register("budget", lambda: calls.append(1), interval_seconds=300)

        loop.tick()  # t=0, last=0 → 0 - 0 = 0 < 300, not fired
        self.assertEqual(len(calls), 0)

        fake_now[0] = 299
        loop.tick()
        self.assertEqual(len(calls), 0)

        fake_now[0] = 300
        loop.tick()
        self.assertEqual(len(calls), 1)


class TestMaintenanceLoopStopEvent(unittest.TestCase):
    """Loop stops cleanly when stop event is set."""

    def test_loop_stops_on_event(self):
        stop = threading.Event()
        loop = MaintenanceLoop(sleep_interval=0.01)
        calls = []
        loop.register("task", lambda: calls.append(1), interval_seconds=0)

        stop.set()  # Stop before it even starts
        loop.run(stop)
        # Should exit quickly without blocking

    def test_loop_runs_until_stop(self):
        stop = threading.Event()
        loop = MaintenanceLoop(sleep_interval=0.01)
        calls = []
        loop.register("task", lambda: calls.append(1), interval_seconds=0)

        def stopper():
            time.sleep(0.05)
            stop.set()

        t = threading.Thread(target=stopper)
        t.start()
        loop.run(stop)
        t.join()
        # Tasks fired at least once
        self.assertGreater(len(calls), 0)


class TestMaintenanceLoopExceptionHandling(unittest.TestCase):
    """Exceptions in tasks are caught and don't kill the loop."""

    def test_failing_task_does_not_crash_loop(self):
        loop = MaintenanceLoop()

        def bad():
            raise RuntimeError("boom")

        loop.register("bad_task", bad, interval_seconds=0)
        # run_task should not propagate
        try:
            loop.run_task("bad_task")
        except RuntimeError:
            self.fail("run_task should suppress exceptions")

    def test_tick_continues_after_task_failure(self):
        loop, fake_now = TestMaintenanceLoopFakeClock._make_loop_with_fake_time(
            TestMaintenanceLoopFakeClock()
        )
        calls = []

        def bad():
            raise RuntimeError("boom")

        loop.register("bad", bad, interval_seconds=0)
        loop.register("good", lambda: calls.append(1), interval_seconds=0)

        loop.tick()
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
