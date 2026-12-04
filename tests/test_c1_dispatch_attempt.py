"""Tests for DispatchAttempt — C1/C5 architecture refactor.

These tests verify the attempt module in isolation, without SQLite or a live provider.
"""
from __future__ import annotations

import pytest

try:
    from dispatch_attempt import (
        AttemptResult,
        Completed,
        Retryable,
        Terminal,
        DispatchAttempt,
        ChainState,
        BudgetSnapshot,
    )
    from openrouter_provider import ProviderError
except ModuleNotFoundError:
    from scripts.dispatch_attempt import (
        AttemptResult,
        Completed,
        Retryable,
        Terminal,
        DispatchAttempt,
        ChainState,
        BudgetSnapshot,
    )
    from scripts.openrouter_provider import ProviderError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _provider_ok(payload, stage):
    return {"choices": [{"message": {"content": "ok"}}]}


def _provider_429(payload, stage):
    raise ProviderError("rate limited", retryable=True, status_code=429, retry_after=10.0)


def _provider_500(payload, stage):
    raise ProviderError("server error", retryable=True, status_code=500)


def _provider_bad_request(payload, stage):
    raise ProviderError("bad model", retryable=False, status_code=400)


def _provider_empty(payload, stage):
    return {"choices": [{"message": {"content": ""}}]}


def _chain(alias, pos):
    chains = {
        "fast-free": ["fast-free", "slow-free"],
        "slow-free": ["slow-free"],
        "only-free": ["only-free"],
    }
    lst = chains.get(alias, [alias])
    return lst[pos] if pos < len(lst) else None


def _make_attempt(
    alias="fast-free",
    chain_position=0,
    model_attempts=0,
    total_attempts=0,
    max_total=6,
    max_per_model=2,
    cooldowns=None,
    chain_resolver=_chain,
    ranker=None,
):
    state = ChainState(
        chain_position=chain_position,
        model_attempts=model_attempts,
        total_attempts=total_attempts,
        alias=alias,
        max_total_attempts=max_total,
        max_attempts_per_model=max_per_model,
        cooldowns=cooldowns or {},
    )
    budget = BudgetSnapshot(credit_exhausted=False)
    return DispatchAttempt(chain_state=state, budget=budget, chain_resolver=chain_resolver, ranker=ranker)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

class TestCompleted:
    def test_returns_completed_on_success(self):
        attempt = _make_attempt()
        result = attempt.run(_provider_ok, now=0.0)
        assert isinstance(result, Completed)
        assert result.result["choices"][0]["message"]["content"] == "ok"

    def test_completed_carries_used_alias(self):
        attempt = _make_attempt(alias="fast-free", chain_position=0)
        result = attempt.run(_provider_ok, now=0.0)
        assert isinstance(result, Completed)
        assert result.model_alias == "fast-free"

    def test_empty_content_is_retryable(self):
        attempt = _make_attempt()
        result = attempt.run(_provider_empty, now=0.0)
        assert isinstance(result, Retryable)


# ---------------------------------------------------------------------------
# Non-retryable failure → Terminal
# ---------------------------------------------------------------------------

class TestTerminal:
    def test_non_retryable_error_is_terminal(self):
        attempt = _make_attempt()
        result = attempt.run(_provider_bad_request, now=0.0)
        assert isinstance(result, Terminal)
        assert result.reason == "failed"

    def test_chain_exhausted_is_terminal_needs_review(self):
        # Resolver returns None immediately (chain exhausted before we start)
        attempt = _make_attempt(alias="fast-free", chain_position=2, chain_resolver=_chain)
        result = attempt.run(_provider_ok, now=0.0)
        assert isinstance(result, Terminal)
        assert result.reason == "needs_review"

    def test_total_attempts_exhausted_is_terminal_needs_review(self):
        # total_attempts == max_total means this is the last allowed attempt;
        # after the call fails the budget check fires and returns needs_review.
        attempt = _make_attempt(total_attempts=6, max_total=6)
        result = attempt.run(_provider_500, now=0.0)
        assert isinstance(result, Terminal)
        assert result.reason == "needs_review"

    def test_total_attempts_not_yet_exhausted_is_retryable(self):
        # total_attempts < max_total: failure should be Retryable, not Terminal.
        attempt = _make_attempt(total_attempts=5, max_total=6)
        result = attempt.run(_provider_500, now=0.0)
        assert isinstance(result, Retryable)


# ---------------------------------------------------------------------------
# Retryable failure → Retryable
# ---------------------------------------------------------------------------

class TestRetryable:
    def test_500_error_is_retryable(self):
        # model_attempts=0 means no prior attempt on this model; after failure stays at 0 (same model).
        attempt = _make_attempt(model_attempts=0)
        result = attempt.run(_provider_500, now=0.0)
        assert isinstance(result, Retryable)
        assert result.next_chain_position == 0  # same model
        assert result.next_model_attempts == 0

    def test_429_sets_cooldown_on_current_model(self):
        attempt = _make_attempt(alias="fast-free")
        result = attempt.run(_provider_429, now=100.0)
        assert isinstance(result, Retryable)
        assert "fast-free" in result.model_cooldowns
        # retry_after=10 + 2 buffer minimum clamped to [5, 120]
        assert result.model_cooldowns["fast-free"] > 100.0

    def test_model_attempts_exhausted_advances_chain(self):
        # model_attempts == max_per_model means this attempt is the Nth; advance chain.
        attempt = _make_attempt(model_attempts=2, max_per_model=2)
        result = attempt.run(_provider_500, now=0.0)
        assert isinstance(result, Retryable)
        assert result.next_chain_position == 1
        assert result.next_model_attempts == 0

    def test_chain_exhaustion_after_model_attempts_gives_needs_review(self):
        # model at pos 0 is 'only-free', chain has no fallbacks
        attempt = _make_attempt(alias="only-free", model_attempts=2, max_per_model=2)
        result = attempt.run(_provider_500, now=0.0)
        assert isinstance(result, Terminal)
        assert result.reason == "needs_review"


# ---------------------------------------------------------------------------
# Cooldown skipping
# ---------------------------------------------------------------------------

class TestCooldown:
    def test_cooled_model_is_skipped_to_next(self):
        cooldowns = {"fast-free": 999.0}  # far future
        attempt = _make_attempt(alias="fast-free", cooldowns=cooldowns)
        result = attempt.run(_provider_ok, now=0.0)
        # Should still succeed via slow-free at position 1
        assert isinstance(result, Completed)
        assert result.model_alias == "slow-free"

    def test_all_cooled_gives_terminal_needs_review(self):
        cooldowns = {"fast-free": 999.0, "slow-free": 999.0}
        attempt = _make_attempt(alias="fast-free", cooldowns=cooldowns)
        result = attempt.run(_provider_ok, now=0.0)
        assert isinstance(result, Terminal)
        assert result.reason == "needs_review"


# ---------------------------------------------------------------------------
# Budget exhaustion
# ---------------------------------------------------------------------------

class TestBudget:
    def test_credit_exhausted_returns_terminal_hold(self):
        state = ChainState(
            chain_position=0, model_attempts=0, total_attempts=0,
            alias="fast-free", max_total_attempts=6, max_attempts_per_model=2, cooldowns={},
        )
        budget = BudgetSnapshot(credit_exhausted=True)
        attempt = DispatchAttempt(
            chain_state=state, budget=budget, chain_resolver=_chain, ranker=None
        )
        result = attempt.run(_provider_ok, now=0.0)
        assert isinstance(result, Terminal)
        assert result.reason == "credit_exhausted"


# ---------------------------------------------------------------------------
# No chain resolver (pass-through mode)
# ---------------------------------------------------------------------------

class TestNoChainResolver:
    def test_success_without_resolver(self):
        state = ChainState(
            chain_position=0, model_attempts=0, total_attempts=0,
            alias="fast-free", max_total_attempts=6, max_attempts_per_model=2, cooldowns={},
        )
        budget = BudgetSnapshot(credit_exhausted=False)
        attempt = DispatchAttempt(chain_state=state, budget=budget, chain_resolver=None, ranker=None)
        payload = {"request": {"model": "fast-free", "messages": []}}
        result = attempt.run(_provider_ok, now=0.0, payload=payload)
        assert isinstance(result, Completed)
