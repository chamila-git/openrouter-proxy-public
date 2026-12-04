"""MaintenanceLoop — periodic background task runner.

Usage::

    loop = MaintenanceLoop()
    loop.register("budget_refresh", budget_fn, interval_seconds=300)
    loop.register("purge",          purge_fn,  interval_seconds=86400)
    loop.register("dead_letter",    dl_fn,     interval_seconds=10)

    stop = threading.Event()
    loop.run(stop)   # blocks until stop is set
"""
from __future__ import annotations

import threading
import time
from typing import Callable


class MaintenanceLoop:
    """Run registered callables at their configured intervals.

    Parameters
    ----------
    now_fn:
        Callable returning the current time (float seconds).  Defaults to
        ``time.time``.  Inject a fake clock in tests.
    sleep_interval:
        How long ``run`` sleeps between ticks (seconds).
    """

    def __init__(
        self,
        now_fn: Callable[[], float] | None = None,
        sleep_interval: float = 1.0,
    ) -> None:
        self._now = now_fn or time.time
        self._sleep_interval = sleep_interval
        # name → (fn, interval_seconds, last_run_at)
        self._tasks: dict[str, tuple[Callable[[], None], float, float]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, name: str, fn: Callable[[], None], interval_seconds: float) -> None:
        """Register a periodic task.  Replaces any existing task with the same name."""
        self._tasks[name] = (fn, interval_seconds, 0.0)

    def run_task(self, name: str) -> None:
        """Run a single named task immediately, suppressing exceptions."""
        if name not in self._tasks:
            raise KeyError(name)
        fn, interval, last = self._tasks[name]
        try:
            fn()
        except Exception as exc:
            print(f"maintenance_loop: task '{name}' raised {exc!r}")

    def tick(self) -> None:
        """Check all tasks and fire those that are due."""
        now = self._now()
        for name, (fn, interval, last) in list(self._tasks.items()):
            if now - last >= interval:
                try:
                    fn()
                except Exception as exc:
                    print(f"maintenance_loop: task '{name}' raised {exc!r}")
                # Update last_run_at regardless of success/failure.
                fn_, interval_, _ = self._tasks[name]
                self._tasks[name] = (fn_, interval_, now)

    def run(self, stop_event: threading.Event) -> None:
        """Block until *stop_event* is set, calling ``tick()`` in a loop."""
        while not stop_event.is_set():
            self.tick()
            stop_event.wait(timeout=self._sleep_interval)
