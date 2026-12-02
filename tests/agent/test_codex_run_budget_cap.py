"""Resolver-level regression tests for #162947 - the codex large-context stale
floor must not override the run-budget cap on implicit non-streaming timeouts.

Both non-streaming codex paths (_resolve_nonstream_watchdogs and the inline
_resolve_direct_stale_timeout) applied _bound_openai_codex_stale_timeout AFTER
_compute_non_stream_stale_timeout's run-budget cap, so the 600/900/1200s
large-context floor undid the cap: one hung non-streaming codex_responses call
could outlive the run by an order of magnitude (budget=160s observed hanging
1020s). The cap is now re-applied last for implicit timeouts; an explicit
stale-timeout configuration stays exempt from the cap.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())

from agent import chat_completion_helpers as h

NOW = 10_000.0


@pytest.fixture
def frozen_clock(monkeypatch):
    monkeypatch.setattr(h.time, "time", lambda: NOW)
    monkeypatch.delenv("HERMES_CODEX_HARD_TIMEOUT_SECONDS", raising=False)
    return monkeypatch


def _make_agent(run_budget=160.0, elapsed=0.0, explicit=False, stale=80.0,
                provider="xai-oauth", base_url="https://api.x.ai/v1"):
    """A codex_responses agent on a hosted endpoint whose (already budget-capped)
    implicit stale timeout is `stale` seconds."""
    agent = MagicMock()
    agent.provider = provider
    agent.api_mode = "codex_responses"
    agent.base_url = base_url
    agent._base_url_lower = base_url
    agent._base_url_hostname = base_url.split("//", 1)[-1].split("/", 1)[0]
    agent.run_budget_seconds = run_budget
    agent._run_budget_started_at = (NOW - elapsed) if run_budget else None
    agent._stale_timeout_is_explicit = lambda: explicit
    agent._compute_non_stream_stale_timeout = lambda api_kwargs: stale
    return agent


def _large_payload(chars=450_000):
    # estimate_request_context_tokens divides chars by 4: ~112k tokens -> 1200s floor.
    return {"messages": [{"role": "user", "content": "x" * chars}]}


@pytest.mark.parametrize("provider,base_url", [
    ("xai-oauth", "https://api.x.ai/v1"),
    ("openai", "https://api.openai.com/v1"),
])
def test_run_budget_cap_survives_large_context_floor(frozen_clock, provider, base_url):
    agent = _make_agent(provider=provider, base_url=base_url)
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload())
    assert wd.stale_timeout == 80.0  # max(60, remaining 160 * 0.5)


def test_run_budget_cap_survives_floor_responses_input_payload(frozen_clock):
    # Responses-API wire shape: tokens estimated from `input`, not `messages`.
    agent = _make_agent()
    wd = h._resolve_nonstream_watchdogs(agent, {"input": "x" * 450_000})
    assert wd.stale_timeout == 80.0


def test_run_budget_cap_tightens_as_budget_drains(frozen_clock):
    # 100s of a 160s budget gone: remaining 60s -> cap = max(60, 30) = 60s.
    agent = _make_agent(elapsed=100.0)
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload(chars=220_000))
    assert wd.stale_timeout == 60.0


def test_inline_cron_path_also_capped(frozen_clock):
    agent = _make_agent()
    assert h._resolve_direct_stale_timeout(agent, _large_payload()) == 80.0


def test_explicit_stale_timeout_remains_exempt_from_run_budget(frozen_clock):
    # An explicit stale-timeout config is exempt from the cap; the codex floor
    # raising it is pre-existing behavior, unchanged by this fix.
    agent = _make_agent(explicit=True)
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload())
    assert wd.stale_timeout == 1200.0


def test_floor_applies_when_no_run_budget(frozen_clock):
    agent = _make_agent(run_budget=None)
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload())
    assert wd.stale_timeout == 1200.0


def test_small_context_timeout_unchanged(frozen_clock):
    # Below the 10k-token floor threshold the floor never engages.
    agent = _make_agent()
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload(chars=10_000))
    assert wd.stale_timeout == 80.0


def test_stricter_hard_ceiling_wins_over_run_budget(frozen_clock):
    # A 45s configured hard ceiling stays the final word: the re-applied
    # run-budget cap must never RAISE a stricter existing ceiling.
    frozen_clock.setenv("HERMES_CODEX_HARD_TIMEOUT_SECONDS", "45")
    agent = _make_agent()
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload())
    assert wd.stale_timeout == 45.0


def test_hard_ceiling_disabled_still_capped_by_run_budget(frozen_clock):
    frozen_clock.setenv("HERMES_CODEX_HARD_TIMEOUT_SECONDS", "0")
    agent = _make_agent()
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload())
    assert wd.stale_timeout == 80.0


def test_local_endpoint_never_gets_codex_floor(frozen_clock):
    # Local responses endpoints skip the codex floor entirely.
    agent = _make_agent(provider="custom", base_url="http://127.0.0.1:11434/v1")
    wd = h._resolve_nonstream_watchdogs(agent, _large_payload())
    assert wd.stale_timeout == 80.0
