"""Account-scoped rate limit budget for the OpenRouter proxy."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, fields, replace
from typing import Any


@dataclass(frozen=True)
class AccountBudget:
    """Immutable snapshot of the current account budget state."""
    rpm_cap: int = 18
    credit_limit: float | None = None
    credit_used: float = 0.0
    usage_daily: float | None = None
    usage_weekly: float | None = None
    usage_monthly: float | None = None
    byok_usage_daily: float | None = None
    byok_usage_weekly: float | None = None
    byok_usage_monthly: float | None = None
    limit_reset: str | None = None
    rpm_remaining: int | None = None
    last_synced_at: float = 0.0

    def is_credit_exhausted(self) -> bool:
        if self.credit_limit is None:
            return False
        return self.credit_used >= self.credit_limit

    def credits_remaining(self) -> float | None:
        if self.credit_limit is None:
            return None
        return max(0.0, self.credit_limit - self.credit_used)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rpm_cap": self.rpm_cap,
            "rpm_remaining": self.rpm_remaining,
            "credit_limit": self.credit_limit,
            "credit_used": self.credit_used,
            "usage_daily": self.usage_daily,
            "usage_weekly": self.usage_weekly,
            "usage_monthly": self.usage_monthly,
            "byok_usage_daily": self.byok_usage_daily,
            "byok_usage_weekly": self.byok_usage_weekly,
            "byok_usage_monthly": self.byok_usage_monthly,
            "limit_reset": self.limit_reset,
            "credits_remaining": self.credits_remaining(),
            "is_credit_exhausted": self.is_credit_exhausted(),
            "last_synced_at": self.last_synced_at,
        }


# Build set of valid AccountBudget field names once for fast validation.
_BUDGET_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(AccountBudget))


class BudgetStore:
    """Thread-safe container for AccountBudget.

    Callers:
    - read via ``snapshot()`` which returns a frozen ``AccountBudget`` copy.
    - write via ``apply(**kwargs)`` which merges fields under a lock.
    - ``sync_from_auth_key`` / ``sync_from_response_headers`` delegate to ``apply``.
    - ``to_dict`` / ``rpm_cap`` convenience properties forward to the snapshot.
    """

    def __init__(self, **initial_values: Any) -> None:
        # Validate up-front so bad field names fail loudly.
        unknown = set(initial_values) - _BUDGET_FIELD_NAMES
        if unknown:
            raise ValueError(f"Unknown AccountBudget fields: {unknown}")
        self._lock = threading.Lock()
        self._current = AccountBudget(**initial_values)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def snapshot(self) -> AccountBudget:
        """Return a frozen copy of the current budget state."""
        with self._lock:
            return self._current

    def apply(self, **kwargs: Any) -> None:
        """Merge the given fields into the current budget under the lock."""
        unknown = set(kwargs) - _BUDGET_FIELD_NAMES
        if unknown:
            raise ValueError(f"Unknown AccountBudget fields: {unknown}")
        with self._lock:
            self._current = replace(self._current, **kwargs)

    # ------------------------------------------------------------------
    # Convenience helpers (mirror old AccountBudget mutation methods)
    # ------------------------------------------------------------------

    def sync_from_auth_key(self, data: dict[str, Any]) -> None:
        """Parse auth-key API response and apply updates under the lock."""
        snap = self.snapshot()
        updates: dict[str, Any] = {}

        rate_limit = data.get("rate_limit") or {}
        requests_cap = rate_limit.get("requests")
        interval = rate_limit.get("interval", "")
        if isinstance(requests_cap, int) and requests_cap > 0:
            if interval.endswith("s"):
                secs = float(interval[:-1]) or 1.0
                updates["rpm_cap"] = max(1, int(requests_cap * 60 / secs))
            elif interval.endswith("m"):
                mins = float(interval[:-1]) or 1.0
                updates["rpm_cap"] = max(1, int(requests_cap / mins))
            else:
                updates["rpm_cap"] = requests_cap

        limit = data.get("limit")
        if limit is not None:
            try:
                updates["credit_limit"] = float(limit)
            except (TypeError, ValueError):
                updates["credit_limit"] = None

        credit_used = snap.credit_used
        usage = data.get("usage")
        if usage is not None:
            try:
                credit_used = float(usage)
            except (TypeError, ValueError):
                pass

        for fname in (
            "usage_daily",
            "usage_weekly",
            "usage_monthly",
            "byok_usage_daily",
            "byok_usage_weekly",
            "byok_usage_monthly",
        ):
            value = data.get(fname)
            if value is not None:
                try:
                    updates[fname] = float(value)
                except (TypeError, ValueError):
                    pass

        limit_reset = data.get("limit_reset")
        if limit_reset is not None:
            updates["limit_reset"] = str(limit_reset)

        # Resolve credit_limit for limit_remaining calculation.
        resolved_credit_limit = updates.get("credit_limit", snap.credit_limit)
        limit_remaining = data.get("limit_remaining")
        if limit_remaining is not None and resolved_credit_limit is not None:
            try:
                used_from_remaining = resolved_credit_limit - float(limit_remaining)
                credit_used = max(credit_used, used_from_remaining)
            except (TypeError, ValueError):
                pass

        updates["credit_used"] = credit_used
        updates["last_synced_at"] = time.time()
        self.apply(**updates)

    def sync_from_response_headers(self, headers: dict[str, str]) -> None:
        """Parse rate-limit response headers and apply updates under the lock."""
        updates: dict[str, Any] = {}

        limit_hdr = headers.get("X-RateLimit-Limit-Requests") or headers.get("X-RateLimit-Limit")
        if limit_hdr:
            try:
                updates["rpm_cap"] = int(limit_hdr)
            except (ValueError, TypeError):
                pass

        remaining_hdr = headers.get("X-RateLimit-Remaining-Requests") or headers.get("X-RateLimit-Remaining")
        if remaining_hdr:
            try:
                updates["rpm_remaining"] = int(remaining_hdr)
            except (ValueError, TypeError):
                pass

        if updates:
            self.apply(**updates)

    def to_dict(self) -> dict[str, Any]:
        return self.snapshot().to_dict()

    @property
    def rpm_cap(self) -> int:
        return self.snapshot().rpm_cap

    def is_credit_exhausted(self) -> bool:
        return self.snapshot().is_credit_exhausted()
