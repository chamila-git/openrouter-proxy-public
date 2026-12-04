"""DispatchAttempt — single-owner for one attempt against one model in a chain.

Input:  ChainState + BudgetSnapshot + chain_resolver + ranker + payload
Output: Completed | Retryable | Terminal

This module absorbs:
  - chain resolution (map_payload / resolve_chain from openrouter_provider — C5)
  - cooldown skipping
  - retry classification
  - per-model attempt budgeting
  - chain advancement

proxy_queue becomes a scheduler that persists the outcome.
openrouter_provider becomes a pure HTTP client.
"""
from __future__ import annotations

import json
import re
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    from openrouter_provider import ProviderError, validate_result
except ModuleNotFoundError:
    from scripts.openrouter_provider import ProviderError, validate_result


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChainState:
    alias: str
    chain_position: int
    model_attempts: int
    total_attempts: int
    max_total_attempts: int
    max_attempts_per_model: int
    cooldowns: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BudgetSnapshot:
    credit_exhausted: bool


# Result ADT
class AttemptResult:
    pass


@dataclass(frozen=True)
class Completed(AttemptResult):
    result: dict[str, Any]
    model_alias: str
    latency_ms: float


@dataclass(frozen=True)
class Retryable(AttemptResult):
    error_message: str
    next_chain_position: int
    next_model_attempts: int
    retry_after: float
    model_cooldowns: dict[str, float]      # merged cooldowns (existing + new)
    failure_class: str                     # for ranker


@dataclass(frozen=True)
class Terminal(AttemptResult):
    reason: str        # "failed" | "needs_review" | "credit_exhausted"
    error_message: str
    model_alias: str | None = None
    failure_class: str | None = None


# ---------------------------------------------------------------------------
# Failure helpers (moved from proxy_queue / provider)
# ---------------------------------------------------------------------------

_RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


def _is_retryable(exc: Exception) -> bool:
    retryable = getattr(exc, "retryable", None)
    if retryable is not None:
        return bool(retryable)
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return True
    return _legacy_retryable(str(exc))


def _legacy_retryable(error: str) -> bool:
    lowered = error.lower()
    return (
        "http 429" in lowered
        or "temporarily rate-limited" in lowered
        or "retry_after_seconds" in lowered
        or ("provider returned error" in lowered and '"code":429' in lowered)
    )


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _retry_after_secs(exc: Exception) -> float:
    ra = getattr(exc, "retry_after", None)
    if ra is not None:
        return min(max(float(ra) + 2.0, 5.0), 120.0)
    return _retry_after_from_string(str(exc))


def _retry_after_from_string(error: str) -> float:
    match = re.search(r'"retry_after_seconds"(?:_raw)?\s*:\s*([0-9.]+)', error)
    if match:
        return min(max(float(match.group(1)) + 2.0, 5.0), 120.0)
    header = re.search(r'"Retry-After"\s*:\s*"([0-9.]+)"', error)
    if header:
        return min(max(float(header.group(1)) + 2.0, 5.0), 120.0)
    return 30.0


def _classify_failure(exc: Exception) -> str:
    code = _status_code(exc)
    if code == 429:
        return "rate_limit"
    if code and code >= 500:
        return "provider_error"
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    ra = getattr(exc, "retryable", None)
    if ra is False:
        return "bad_request"
    return "unknown"


# ---------------------------------------------------------------------------
# ModelChain — single owner of chain traversal logic (C3)
# ---------------------------------------------------------------------------

class ModelChain:
    """Value object representing the current position in a model fallback chain.

    Owns: alias ordering (with ranker re-sort), cooldown skipping, exhaustion check,
    and chain advancement. Callers never thread raw (position, cooldowns) tuples.
    """

    def __init__(
        self,
        alias: str,
        ordered_chain: list[str],
        position: int,
        cooldowns: dict[str, float],
    ) -> None:
        self._alias = alias
        self._chain = ordered_chain   # ordered by ranker at build time
        self._position = position
        self._cooldowns = cooldowns

    @classmethod
    def build(
        cls,
        alias: str,
        models: dict[str, Any],
        ranker: Any | None,
        cooldowns: dict[str, float],
        position: int = 0,
    ) -> "ModelChain":
        model_config = models.get(alias)
        if model_config is None:
            ordered = [alias]
        else:
            ordered = [alias, *model_config.get("fallbacks", [])]
            if ranker is not None:
                ordered = ranker.sorted_aliases(ordered)
        return cls(alias, ordered, position, dict(cooldowns))

    def current(self, now: float) -> str | None:
        """Return the first non-cooled alias at or after current position, or None."""
        pos = self._position
        while pos < len(self._chain):
            candidate = self._chain[pos]
            if self._cooldowns.get(candidate, 0.0) <= now:
                return candidate
            pos += 1
        return None

    def current_position(self, now: float) -> int | None:
        """Return the index of the first non-cooled alias, or None if exhausted."""
        pos = self._position
        while pos < len(self._chain):
            if self._cooldowns.get(self._chain[pos], 0.0) <= now:
                return pos
            pos += 1
        return None

    def advance(self, cooldowns: dict[str, float], now: float = 0.0) -> "ModelChain":
        """Return a new ModelChain starting after the current used position, with updated cooldowns."""
        used_pos = self.current_position(now=now)
        next_pos = (used_pos + 1) if used_pos is not None else len(self._chain)
        return ModelChain(self._alias, self._chain, next_pos, dict(cooldowns))

    def is_exhausted(self, now: float) -> bool:
        return self.current(now=now) is None


# Keep free function for backward-compat callers (dispatch_attempt internals).
def resolve_model_chain(
    alias: str,
    chain_position: int,
    models: dict[str, Any],
    ranker: Any | None,
    cooldowns: dict[str, float],
    now: float,
) -> tuple[str, int] | None:
    """Thin wrapper over ModelChain for legacy callers."""
    mc = ModelChain.build(alias, models, ranker, cooldowns, chain_position)
    used_pos = mc.current_position(now=now)
    if used_pos is None:
        return None
    return mc.current(now=now), used_pos


def map_payload(payload: dict[str, Any], alias: str, models: dict[str, Any]) -> dict[str, Any]:
    """Resolve proxy alias to OpenRouter ID and return a flat request payload."""
    request = dict(payload.get("request", payload))
    model_config = models.get(alias)
    if not model_config:
        raise ProviderError(f"unknown proxy model alias: {alias}", retryable=False)
    request["model"] = model_config["openrouter_id"]
    return request


# ---------------------------------------------------------------------------
# DispatchAttempt
# ---------------------------------------------------------------------------

_DEFAULT_MODELS_PATH = Path(__file__).resolve().parents[1] / "models.json"


class DispatchAttempt:
    """Execute one attempt for a queued task.

    chain_resolver: Callable[[alias, position], alias | None] — provided by the queue
    when it already has one wired. If None, the attempt resolves the chain itself
    from models_path.
    ranker: optional ModelRanker — for chain re-ordering and outcome recording.
    """

    def __init__(
        self,
        chain_state: ChainState,
        budget: BudgetSnapshot,
        chain_resolver: Callable[[str, int], str | None] | None = None,
        ranker: Any | None = None,
        models_path: Path = _DEFAULT_MODELS_PATH,
    ):
        self.state = chain_state
        self.budget = budget
        self.chain_resolver = chain_resolver
        self.ranker = ranker
        self._models: dict[str, Any] | None = None
        self._models_path = models_path

    def _get_models(self) -> dict[str, Any]:
        if self._models is None:
            self._models = json.loads(self._models_path.read_text(encoding="utf-8"))
        return self._models

    def _build_chain(self) -> ModelChain:
        s = self.state
        if self.chain_resolver is not None:
            # Build a synthetic ordered list by walking the external resolver.
            ordered: list[str] = []
            pos = 0
            while True:
                alias = self.chain_resolver(s.alias, pos)
                if alias is None:
                    break
                ordered.append(alias)
                pos += 1
            return ModelChain(s.alias, ordered, s.chain_position, dict(s.cooldowns))
        return ModelChain.build(s.alias, self._get_models(), self.ranker, s.cooldowns, s.chain_position)

    def _resolve_alias(self, now: float) -> tuple[str, int] | None:
        mc = self._build_chain()
        used_pos = mc.current_position(now=now)
        if used_pos is None:
            return None
        return mc.current(now=now), used_pos

    def run(
        self,
        provider: Callable[[dict[str, Any], str], dict[str, Any]],
        now: float | None = None,
        payload: dict[str, Any] | None = None,
    ) -> AttemptResult:
        now = time.time() if now is None else now
        s = self.state

        # Budget gate.
        if self.budget.credit_exhausted:
            return Terminal(reason="credit_exhausted", error_message="account credits exhausted", model_alias=None)

        # Resolve which model to try.
        resolved = self._resolve_alias(now)
        if resolved is None:
            return Terminal(reason="needs_review", error_message="model chain exhausted", model_alias=None)
        used_alias, used_position = resolved

        # Build the effective payload for the provider.
        if payload is None:
            # When called from the queue the payload already has "request" embedded.
            # We pass the whole queued envelope; provider strips it via map_payload.
            effective_payload = {**{"request": {"model": used_alias}}}
        else:
            effective_payload = {**payload, "request": {**payload.get("request", {}), "model": used_alias}}

        stage = "classify"  # default; queue overrides when it wraps us

        call_start = time.time()
        try:
            result = provider(effective_payload, stage)
            validate_result(result)
        except Exception as exc:
            failure_class = _classify_failure(exc)
            if self.ranker is not None:
                self.ranker.record_failure(used_alias, failure_class=failure_class, now=now)
            return self._handle_failure(exc, used_alias, used_position, failure_class, now)

        latency_ms = (time.time() - call_start) * 1000
        if self.ranker is not None:
            self.ranker.record_success(used_alias, latency_ms=latency_ms, now=now)
        return Completed(result=result, model_alias=used_alias, latency_ms=latency_ms)

    def _handle_failure(
        self,
        exc: Exception,
        used_alias: str,
        used_position: int,
        failure_class: str,
        now: float,
    ) -> AttemptResult:
        s = self.state
        error_message = str(exc)

        if not _is_retryable(exc):
            return Terminal(reason="failed", error_message=error_message, model_alias=used_alias, failure_class=failure_class)

        # Total attempt budget check (after the call, before deciding to retry).
        if s.total_attempts >= s.max_total_attempts:
            return Terminal(
                reason="needs_review",
                error_message=f"attempt budget exhausted ({s.total_attempts}/{s.max_total_attempts}): {error_message}",
                model_alias=used_alias,
                failure_class=failure_class,
            )

        # Merge new cooldown into existing dict.
        new_cooldowns = dict(s.cooldowns)
        if _status_code(exc) == 429:
            new_cooldowns[used_alias] = now + _retry_after_secs(exc)

        # Decide chain advance.
        # s.model_attempts is already post-incremented by the queue (reflects this attempt).
        new_position = used_position
        new_model_attempts = s.model_attempts
        if new_model_attempts >= s.max_attempts_per_model:
            new_position = used_position + 1
            new_model_attempts = 0
            # Check if the advanced position is exhausted.
            exhausted = self._check_exhausted(s.alias, new_position, new_cooldowns, now)
            if exhausted:
                return Terminal(reason="needs_review", error_message=f"chain exhausted: {error_message}", model_alias=used_alias, failure_class=failure_class)

        return Retryable(
            error_message=error_message,
            next_chain_position=new_position,
            next_model_attempts=new_model_attempts,
            retry_after=_retry_after_secs(exc),
            model_cooldowns=new_cooldowns,
            failure_class=failure_class,
        )

    def _check_exhausted(self, alias: str, position: int, cooldowns: dict[str, float], now: float) -> bool:
        """Return True if no model is available at or after position."""
        if self.chain_resolver is not None:
            ordered: list[str] = []
            pos = 0
            while True:
                a = self.chain_resolver(alias, pos)
                if a is None:
                    break
                ordered.append(a)
                pos += 1
            mc = ModelChain(alias, ordered, position, cooldowns)
        else:
            mc = ModelChain.build(alias, self._get_models(), self.ranker, cooldowns, position)
        return mc.is_exhausted(now=now)
