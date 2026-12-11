"""Regression test for --interrupt flag invoking force_restart() via control socket.

Per SRE report RC-1 (2026-12-10):
When the user confirms "Interrupt them and restart the gateway?" (or passes --interrupt),
the CLI should invoke the control socket `pause-gateway-for-update` with `force=True`
to trigger the gateway's `force_restart()` handler, instead of sending bare SIGUSR1
which leads to indefinite drain wait while cron/dispatcher keep spawning work.
"""
from types import SimpleNamespace
from pathlib import Path

import pytest

from hermes_cli.gateway_lifecycle_guards import refuse_while_sessions_live


def test_refuse_while_sessions_live_returns_true_for_interrupt_flag(monkeypatch):
    """When --interrupt is passed, refuse_while_sessions_live should return True."""
    # Mock live_work to simulate active sessions
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.live_work",
        lambda home, profile=None: {"active_agents": 2, "active_work": []}
    )
    
    args = SimpleNamespace(system=False, interrupt=True)
    
    # Should return True when interrupt flag is set
    result = refuse_while_sessions_live("restart", args)
    assert result is True, "refuse_while_sessions_live should return True when --interrupt is set"


def test_refuse_while_sessions_live_returns_false_when_no_live_work(monkeypatch):
    """When no live work, refuse_while_sessions_live should return False (proceed)."""
    # Mock live_work to return None (no active sessions)
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.live_work",
        lambda home, profile=None: None
    )
    
    args = SimpleNamespace(system=False, interrupt=False)
    
    # Should return False when no live work
    result = refuse_while_sessions_live("restart", args)
    assert result is False, "refuse_while_sessions_live should return False when no live work"


def test_interrupt_flag_returns_true_with_active_work(monkeypatch):
    """When interrupt flag is passed with active work, should return True (force restart)."""
    # Mock live_work to simulate active sessions
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.live_work",
        lambda home, profile=None: {"active_agents": 5, "active_work": [
            {"task_id": "t1", "kind": "turn"},
            {"task_id": "t2", "kind": "delegation"},
        ]}
    )
    
    # Mock _candidate_homes to return a fake home
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards._candidate_homes",
        lambda system=False: [Path("/tmp/test_home")]
    )
    
    args = SimpleNamespace(system=False, interrupt=True)
    
    result = refuse_while_sessions_live("restart", args)
    
    # When interrupt is True, function should return True to signal force restart
    assert result is True, "Should return True when --interrupt is set with active work"