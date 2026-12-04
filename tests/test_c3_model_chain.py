"""Tests for ModelChain — C3 architecture refactor.

ModelChain owns the chain concept: given an alias + models config + ranker +
cooldowns + position, it exposes current(), advance(), and is_exhausted()
without callers threading raw (position, cooldowns) tuples.
"""
from __future__ import annotations

import pytest

try:
    from dispatch_attempt import ModelChain
except ModuleNotFoundError:
    from scripts.dispatch_attempt import ModelChain


MODELS = {
    "fast-free": {"openrouter_id": "vendor/fast:free", "fallbacks": ["slow-free", "last-free"]},
    "slow-free": {"openrouter_id": "vendor/slow:free", "fallbacks": []},
    "last-free": {"openrouter_id": "vendor/last:free", "fallbacks": []},
    "solo-free": {"openrouter_id": "vendor/solo:free", "fallbacks": []},
}


def chain(alias="fast-free", position=0, cooldowns=None):
    return ModelChain.build(alias, MODELS, ranker=None, cooldowns=cooldowns or {}, position=position)


class TestCurrent:
    def test_returns_primary_alias_at_position_0(self):
        c = chain()
        assert c.current(now=0.0) == "fast-free"

    def test_returns_none_when_chain_exhausted(self):
        c = chain(position=3)  # past end of 3-entry chain
        assert c.current(now=0.0) is None

    def test_skips_cooled_primary_to_first_fallback(self):
        c = chain(cooldowns={"fast-free": 999.0})
        assert c.current(now=0.0) == "slow-free"

    def test_skips_multiple_cooled_to_reach_last(self):
        c = chain(cooldowns={"fast-free": 999.0, "slow-free": 999.0})
        assert c.current(now=0.0) == "last-free"

    def test_all_cooled_returns_none(self):
        c = chain(cooldowns={"fast-free": 999.0, "slow-free": 999.0, "last-free": 999.0})
        assert c.current(now=0.0) is None

    def test_cooldown_expired_is_available(self):
        c = chain(cooldowns={"fast-free": 5.0})
        assert c.current(now=10.0) == "fast-free"

    def test_unknown_alias_no_fallbacks_returns_alias_at_position_0(self):
        c = ModelChain.build("bare-alias", {}, ranker=None, cooldowns={}, position=0)
        assert c.current(now=0.0) == "bare-alias"

    def test_unknown_alias_at_position_1_returns_none(self):
        c = ModelChain.build("bare-alias", {}, ranker=None, cooldowns={}, position=1)
        assert c.current(now=0.0) is None


class TestAdvance:
    def test_advance_increments_position(self):
        c = chain()
        c2 = c.advance(cooldowns={}, now=0.0)
        assert c2.current(now=0.0) == "slow-free"

    def test_advance_to_exhaustion_returns_exhausted_chain(self):
        c = chain(alias="solo-free")
        c2 = c.advance(cooldowns={}, now=0.0)
        assert c2.current(now=0.0) is None
        assert c2.is_exhausted(now=0.0)

    def test_advance_carries_cooldowns(self):
        c = chain()
        c2 = c.advance(cooldowns={"slow-free": 999.0}, now=0.0)
        # position is 1 (slow-free), but slow-free is on cooldown → skips to last-free
        assert c2.current(now=0.0) == "last-free"


class TestIsExhausted:
    def test_not_exhausted_at_start(self):
        c = chain()
        assert not c.is_exhausted(now=0.0)

    def test_exhausted_past_end(self):
        c = chain(position=3)
        assert c.is_exhausted(now=0.0)

    def test_exhausted_when_all_remaining_are_cooled(self):
        # cooldowns stored in the chain object at build time
        c = chain(position=1, cooldowns={"slow-free": 999.0, "last-free": 999.0})
        assert c.is_exhausted(now=0.0)


class TestAdvanceCooldowns:
    def test_advance_merges_new_cooldowns(self):
        c = chain()
        # advance gets fresh cooldowns dict; resulting chain reflects them
        c2 = c.advance(cooldowns={"fast-free": 999.0, "slow-free": 999.0, "last-free": 999.0}, now=0.0)
        assert c2.is_exhausted(now=0.0)
