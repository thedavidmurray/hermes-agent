"""Keepalive probes must not reconnect-storm a multiplexed gateway when the *event loop* stalled.

Incident inc-v2-ef02be16ac0b2e3c-83211 (2026-12-15 14:38): one blocked gateway event loop made 20
tldraw connections (one per multiplexed profile) report ``TimeoutError`` from
``asyncio.wait_for(session.send_ping(), timeout=30)`` within 29s, marked every one suspect and
reconnected all of them. The remote server was never the problem: ``asyncio.wait_for`` arms its timer
on the loop, so a probe that only reports its timeout long after the deadline proves the loop missed
the timer callback. These tests pin the discriminator (deadline overshoot) and the retry-in-place
policy that keeps a healthy session alive through a loop stall.
"""
from __future__ import annotations

import asyncio

import pytest

from tools.mcp import connection
from tools.mcp.connection import (
    _KEEPALIVE_RPC_TIMEOUT,
    _KEEPALIVE_STALL_RETRIES,
    MCPServerTask,
    _keepalive_stall_overshoot,
)


class _FakeClock:
    """Stand-in for the ``time`` module: only ``monotonic`` is used on the keepalive path."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.value = start

    def monotonic(self) -> float:
        return self.value


@pytest.fixture()
def clock(monkeypatch):
    fake = _FakeClock()
    monkeypatch.setattr(connection, "time", fake)
    return fake


def _server() -> MCPServerTask:
    srv = MCPServerTask("tldraw")
    srv.session = object()  # a live session is enough: the probe itself is stubbed per test
    srv._session_proven = True
    return srv


def _scripted_probe(srv: MCPServerTask, clock: _FakeClock, failures: list[BaseException], *, stall_s: float = 0.0):
    """Replace the probe: burn ``stall_s`` on the fake clock, then raise the next scripted failure."""
    calls: list[int] = []

    async def probe() -> None:
        calls.append(1)
        if stall_s:
            clock.value += stall_s
        if failures:
            raise failures.pop(0)

    srv._keepalive_probe = probe  # type: ignore[method-assign]
    return calls


def test_overshoot_is_zero_for_non_timeout_failures() -> None:
    assert _keepalive_stall_overshoot(ConnectionError("reset"), 0.0, now=10_000.0) == 0.0


def test_overshoot_tracks_late_timer_callback() -> None:
    start = 100.0
    assert _keepalive_stall_overshoot(TimeoutError(), start, now=start + _KEEPALIVE_RPC_TIMEOUT + 0.05) == pytest.approx(0.05)
    assert _keepalive_stall_overshoot(TimeoutError(), start, now=start + 68.0) == pytest.approx(68.0 - _KEEPALIVE_RPC_TIMEOUT)
    # A timer that fired early (or a clock that never advanced) is not evidence of a loop stall.
    assert _keepalive_stall_overshoot(TimeoutError(), start, now=start) == 0.0


def test_stalled_loop_probe_is_retried_without_marking_suspect(clock, caplog) -> None:
    srv = _server()
    calls = _scripted_probe(srv, clock, [TimeoutError()], stall_s=68.0)

    with caplog.at_level("WARNING", logger="tools.mcp.client"):
        assert asyncio.run(srv._keepalive_round(0)) == 0

    assert len(calls) == 2, "a stalled-loop timeout must be re-probed, not treated as a dead connection"
    assert srv._suspect_reason is None
    assert not srv._reconnect_event.is_set()
    assert any("event loop was blocked" in rec.getMessage() for rec in caplog.records)


def test_genuine_timeout_on_a_healthy_loop_still_fails_fast(clock) -> None:
    srv = _server()
    calls = _scripted_probe(srv, clock, [TimeoutError()], stall_s=_KEEPALIVE_RPC_TIMEOUT + 0.02)

    with pytest.raises(TimeoutError):
        asyncio.run(srv._keepalive_round(0))

    assert len(calls) == 1, "a timeout whose timer fired on time means the server hung; reconnect it"


def test_stall_retries_are_bounded(clock) -> None:
    srv = _server()
    calls = _scripted_probe(srv, clock, [TimeoutError() for _ in range(10)], stall_s=68.0)

    with pytest.raises(TimeoutError):
        asyncio.run(srv._keepalive_round(0))

    assert len(calls) == 1 + _KEEPALIVE_STALL_RETRIES


def test_non_timeout_failure_during_a_slow_window_is_not_a_stall(clock) -> None:
    srv = _server()
    calls = _scripted_probe(srv, clock, [ConnectionError("reset by peer")], stall_s=68.0)

    with pytest.raises(ConnectionError):
        asyncio.run(srv._keepalive_round(0))

    assert len(calls) == 1


def test_successful_probe_resets_the_stall_budget(clock) -> None:
    srv = _server()
    scratch: list[BaseException] = [TimeoutError()]

    async def probe() -> None:
        clock.value += 68.0
        if scratch:
            raise scratch.pop(0)

    srv._keepalive_probe = probe  # type: ignore[method-assign]
    assert asyncio.run(srv._keepalive_round(0)) == 0
    assert srv._suspect_reason is None
