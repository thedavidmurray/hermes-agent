"""Fenced leased notify claim: semantics the gateway, TUI and CLI depend on.

Every test drives the public ``hermes_cli.kanban_db_notify`` API (plus the
gateway helper it replaced raw SQL with) against a throwaway kanban DB:

* claim never advances the cursor, so a crash before the send loses nothing;
* the lease is fenced by token *and* expiry, so a stale sender is a no-op;
* confirm is the only path that advances the cursor, and it never regresses;
* release and expiry hand the same events back without marking them seen;
* a concurrent claimant is excluded while a live lease exists;
* no DB transaction is held while the caller performs the external send.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def sub(kanban_home):
    """One task + subscription + two terminal events (cursor pinned before them)."""
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="fenced lease task", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
        kb._append_event(conn, tid, kind="crashed")
        kb._append_event(conn, tid, kind="completed")
        cursor = _cursor(conn, tid)
        return {"conn_tid": tid, "tid": tid, "cursor": cursor, "events": 2}
    finally:
        conn.close()


def _ident(tid):
    return dict(task_id=tid, platform="telegram", chat_id="chat-1")


def _cursor(conn, tid):
    row = conn.execute(
        "SELECT last_event_id FROM kanban_notify_subs WHERE task_id = ?", (tid,)
    ).fetchone()
    return int(row["last_event_id"])


def _lease(conn, tid):
    return conn.execute(
        "SELECT claim_token, claim_expires, claim_pending_cursor "
        "FROM kanban_notify_subs WHERE task_id = ?", (tid,)
    ).fetchone()


def _claim(conn, tid, **kw):
    return kbn.claim_unseen_events_for_sub(conn, **_ident(tid), **kw)


def _expire(conn, tid):
    conn.execute(
        "UPDATE kanban_notify_subs SET claim_expires = ? WHERE task_id = ?",
        (int(time.time()) - 60, tid),
    )
    conn.commit()


# -- pre-send crash ---------------------------------------------------------

def test_claim_does_not_advance_the_cursor(sub):
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
        assert claim is not None
        assert len(claim.events) == 2
        assert claim.old_cursor == sub["cursor"]
        assert _cursor(conn, sub["tid"]) == sub["cursor"]      # UNMOVED
        lease = _lease(conn, sub["tid"])
        assert lease["claim_token"] == claim.token
        assert lease["claim_pending_cursor"] == claim.pending_cursor
        assert claim.pending_cursor > sub["cursor"]
    finally:
        conn.close()


def test_expired_lease_redelivers_the_same_events(sub):
    conn = kbc.connect()
    try:
        first = _claim(conn, sub["tid"])
        _expire(conn, sub["tid"])
        assert _cursor(conn, sub["tid"]) == sub["cursor"]      # expiry marks nothing seen
        second = _claim(conn, sub["tid"])
        assert second is not None
        assert [e.id for e in second.events] == [e.id for e in first.events]
        assert second.token != first.token                     # old holder is fenced out
        assert _cursor(conn, sub["tid"]) == sub["cursor"]
    finally:
        conn.close()


def test_claim_returns_none_when_nothing_is_unseen(sub):
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
        assert kbn.confirm_notify_claim(conn, **_ident(sub["tid"]), claim_token=claim.token)
        assert _claim(conn, sub["tid"]) is None
        assert _claim(conn, "no-such-task") is None
    finally:
        conn.close()


# -- failed send / retry ----------------------------------------------------

def test_release_keeps_the_cursor_and_releases_at_once(sub):
    conn = kbc.connect()
    try:
        first = _claim(conn, sub["tid"])
        assert kbn.release_notify_claim(conn, **_ident(sub["tid"]), claim_token=first.token) is True
        assert _cursor(conn, sub["tid"]) == sub["cursor"]
        assert _lease(conn, sub["tid"])["claim_token"] is None
        second = _claim(conn, sub["tid"])
        assert second is not None
        assert [e.id for e in second.events] == [e.id for e in first.events]
        assert second.token != first.token
    finally:
        conn.close()


def test_confirm_advances_to_the_claimed_range_and_clears_the_lease(sub):
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
        assert kbn.confirm_notify_claim(conn, **_ident(sub["tid"]), claim_token=claim.token) is True
        assert _cursor(conn, sub["tid"]) == claim.pending_cursor
        lease = _lease(conn, sub["tid"])
        assert lease["claim_token"] is None
        assert lease["claim_expires"] is None
        assert lease["claim_pending_cursor"] is None
    finally:
        conn.close()


def test_confirm_accepts_no_caller_cursor(sub):
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
        with pytest.raises(TypeError):
            kbn.confirm_notify_claim(
                conn, **_ident(sub["tid"]), claim_token=claim.token, new_cursor=sub["cursor"] + 99,
            )
        assert _cursor(conn, sub["tid"]) == sub["cursor"]
    finally:
        conn.close()


def test_confirm_never_regresses_a_later_cursor(sub):
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
        later = claim.pending_cursor + 50
        conn.execute(
            "UPDATE kanban_notify_subs SET last_event_id = ? WHERE task_id = ?", (later, sub["tid"]),
        )
        conn.commit()
        assert kbn.confirm_notify_claim(conn, **_ident(sub["tid"]), claim_token=claim.token) is True
        assert _cursor(conn, sub["tid"]) == later             # MAX(), never rewinds
    finally:
        conn.close()


# -- concurrency ------------------------------------------------------------

def test_concurrent_claimant_is_excluded(sub):
    conn = kbc.connect()
    try:
        first = _claim(conn, sub["tid"])
        assert first is not None
        assert _claim(conn, sub["tid"]) is None                # live lease: no second claimant
        assert kbn.confirm_notify_claim(
            conn, **_ident(sub["tid"]), claim_token="not-the-token") is False
        assert _lease(conn, sub["tid"])["claim_token"] == first.token
    finally:
        conn.close()


# -- stale tokens -----------------------------------------------------------

def test_stale_token_confirm_is_a_noop(sub):
    conn = kbc.connect()
    try:
        stale = _claim(conn, sub["tid"])
        _expire(conn, sub["tid"])
        live = _claim(conn, sub["tid"])
        assert kbn.confirm_notify_claim(conn, **_ident(sub["tid"]), claim_token=stale.token) is False
        assert _cursor(conn, sub["tid"]) == sub["cursor"]
        assert _lease(conn, sub["tid"])["claim_token"] == live.token
    finally:
        conn.close()


def test_stale_token_release_is_a_noop(sub):
    conn = kbc.connect()
    try:
        stale = _claim(conn, sub["tid"])
        _expire(conn, sub["tid"])
        live = _claim(conn, sub["tid"])
        assert kbn.release_notify_claim(conn, **_ident(sub["tid"]), claim_token=stale.token) is False
        assert _lease(conn, sub["tid"])["claim_token"] == live.token
        assert _claim(conn, sub["tid"]) is None
    finally:
        conn.close()


def test_confirm_after_expiry_is_a_noop(sub):
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
        _expire(conn, sub["tid"])
        assert kbn.confirm_notify_claim(conn, **_ident(sub["tid"]), claim_token=claim.token) is False
        assert _cursor(conn, sub["tid"]) == sub["cursor"]      # identical crash-loss guard
    finally:
        conn.close()


# -- lease / transaction shape ---------------------------------------------

def test_ttl_is_bounded_and_configurable(sub):
    conn = kbc.connect()
    try:
        now = int(time.time())
        short = _claim(conn, sub["tid"], ttl_seconds=5)
        assert 0 < _lease(conn, sub["tid"])["claim_expires"] - now <= 5
        kbn.release_notify_claim(conn, **_ident(sub["tid"]), claim_token=short.token)
        _claim(conn, sub["tid"])
        assert 0 < _lease(conn, sub["tid"])["claim_expires"] - now <= kbn.DEFAULT_CLAIM_TTL_SECONDS
    finally:
        conn.close()


def test_claim_leaves_no_transaction_open_for_the_send(sub):
    conn = kbc.connect()
    try:
        _claim(conn, sub["tid"])
        # The caller performs the external send on this connection: any open
        # write transaction would pin SQLite for the whole network round-trip.
        assert conn.in_transaction is False
        other = kbc.connect()
        try:
            assert _cursor(other, sub["tid"]) == sub["cursor"]   # readable by another connection
        finally:
            other.close()
    finally:
        conn.close()


# -- gateway wiring ---------------------------------------------------------

def test_gateway_helper_confirms_through_the_api(sub):
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin

    class _Runner(GatewayKanbanWatchersMixin):
        pass

    runner = _Runner()
    conn = kbc.connect()
    try:
        claim = _claim(conn, sub["tid"])
    finally:
        conn.close()
    ident = {"task_id": sub["tid"], "platform": "telegram", "chat_id": "chat-1", "thread_id": ""}
    assert runner._kanban_release_claim(ident, "stale-token") is False
    assert runner._kanban_confirm_claim(ident, claim.token) is True
    conn = kbc.connect()
    try:
        assert _cursor(conn, sub["tid"]) == claim.pending_cursor
    finally:
        conn.close()


def test_notifier_module_imports_without_the_connect_helpers():
    import gateway.kanban_watchers_notifier as notifier

    assert notifier is not None


# -- retry-counter reset ----------------------------------------------------


def test_successful_non_wake_delivery_resets_the_retry_counter(tmp_path, monkeypatch):
    """A landed non-wake delivery clears ``sub_fail_counts`` (defect F1).

    ``sub_fail_counts`` is an in-process dict and ``MAX_SEND_FAILURES`` must
    count *consecutive* failures: a subscription that once accumulated failures
    would otherwise be dropped after 12 cumulative ones and silently stop
    receiving notifications. ``confirm()`` is the success settlement for every
    delivery that is not a requested wake (that branch clears on its own), so
    the reset belongs immediately after it. This tick uses the
    ping-already-landed / claim-resettled shape (the ping checkpoint outlives a
    lost confirm), where ``_send_pings`` sends nothing and cannot clear.
    """
    import asyncio

    from tests.gateway.test_kanban_notifier_wake_only_ordering import (
        RecordingAdapter,
        _make_runner,
        _run_one_notifier_tick,
    )

    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "counter-reset.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn, title="counter reset task", assignee="worker",
            session_id="agent:main:telegram:dm:chat-1",
        )
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1",
            chat_type="dm", delivery_mode="notify",
        )
        kb._append_event(conn, tid, kind="completed")
        event_id = int(conn.execute(
            "SELECT MAX(id) AS id FROM task_events WHERE task_id = ?", (tid,)
        ).fetchone()["id"])
        # The ping landed on an earlier tick whose confirm was lost.
        kbn.record_notify_ping(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", event_id=event_id,
        )
        conn.commit()
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    runner._kanban_sub_fail_counts[(tid, "telegram", "chat-1", "")] = 3
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert adapter.sent == [], "the ping checkpoint must suppress a resend"
    assert adapter.handled == [], "notify mode requests no wake"
    conn = kbc.connect()
    try:
        assert _claim(conn, tid) is None, "the claim must settle as delivered"
    finally:
        conn.close()
    assert runner._kanban_sub_fail_counts == {}, (
        "a landed delivery must reset the retry counter; otherwise the sub is "
        "dropped after MAX_SEND_FAILURES cumulative instead of consecutive failures"
    )
