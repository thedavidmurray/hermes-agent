"""Inbound doors derive an idempotency key: a redelivered webhook / relay / platform message or a
re-fired cron tick returns the card it already made (Pi Durable Gap 3)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    return home


def _count():
    with connect_closing() as conn:
        return conn.execute("SELECT count(*) FROM tasks").fetchone()[0]


@contextmanager
def _inbound(platform, message_id, chat_id="chat-1"):
    """Bind a gateway turn for an inbound message, as the gateway does before the agent runs."""
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    from gateway.session_context import clear_session_vars, set_session_vars

    source = SessionSource(platform=Platform(platform), chat_id=chat_id)
    event = MessageEvent(text="please file a card", source=source, message_id=message_id)
    tokens = set_session_vars(platform=platform, chat_id=chat_id, turn_event=event)
    try:
        yield
    finally:
        clear_session_vars(tokens)


@contextmanager
def _cron_tick(job_id, instant, execution_id):
    from cron.execution_identity import enter_cron_execution, exit_cron_execution

    token = enter_cron_execution({"id": job_id}, execution_id, {"scheduled_instant": instant, "source": "builtin"})
    try:
        yield
    finally:
        exit_cron_execution(token)


def _agent_create(title="Triage alert", body="disk full on host-a", assignee="ops", **extra):
    from tools import kanban_tools as kt

    out = json.loads(kt._handle_create({"title": title, "body": body, "assignee": assignee, **extra}))
    assert out["ok"] is True, out
    return out["task_id"]


@pytest.mark.parametrize("platform", ["webhook", "relay", "telegram"])
def test_replayed_inbound_message_returns_the_first_card(kanban_home, platform):
    with _inbound(platform, "delivery-1"):
        first = _agent_create()
    with _inbound(platform, "delivery-1"):  # the redelivery: same id, same payload
        second = _agent_create()
    assert second == first and _count() == 1


@pytest.mark.parametrize("platform", ["webhook", "relay", "telegram"])
def test_different_payloads_from_one_source_make_distinct_cards(kanban_home, platform):
    with _inbound(platform, "delivery-1"):
        a = _agent_create(body="disk full on host-a")
    with _inbound(platform, "delivery-2"):
        b = _agent_create(body="disk full on host-a")  # new delivery, same text
    with _inbound(platform, "delivery-1"):
        c = _agent_create(body="disk full on host-b")  # same delivery, different card
    assert len({a, b, c}) == 3 and _count() == 3


def test_same_message_id_in_another_chat_is_a_new_event(kanban_home):
    with _inbound("telegram", "7", chat_id="chat-a"):
        a = _agent_create()
    with _inbound("telegram", "7", chat_id="chat-b"):
        b = _agent_create()
    assert a != b


def test_one_message_fanning_out_to_two_assignees_makes_two_cards(kanban_home):
    with _inbound("telegram", "9"):
        a = _agent_create(assignee="reviewer-a")
        b = _agent_create(assignee="reviewer-b")
    assert a != b


def test_whitespace_differences_in_a_redelivery_still_dedupe(kanban_home):
    with _inbound("webhook", "d-1"):
        first = _agent_create(title="Triage alert", body="disk full\non host-a")
    with _inbound("webhook", "d-1"):
        second = _agent_create(title="  Triage   alert ", body="disk full on host-a  ")
    assert first == second


def test_refired_cron_tick_returns_the_first_card(kanban_home):
    tick = "2026-12-04T15:00:00+00:00"
    with _cron_tick("job1", tick, "exec-a"):
        first = _agent_create()
    with _cron_tick("job1", tick, "exec-b"):  # the same occurrence fired again
        second = _agent_create()
    with _cron_tick("job1", "2026-12-04T16:00:00+00:00", "exec-c"):  # the next tick
        third = _agent_create()
    assert first == second and third != first and _count() == 2


def test_explicit_key_wins_over_the_derived_one(kanban_home):
    with _inbound("webhook", "d-1"):
        a = _agent_create(idempotency_key="caller:1")
        b = _agent_create(title="something else", idempotency_key="caller:1")
        c = _agent_create()
    assert a == b and c != a


def test_creates_outside_an_inbound_turn_stay_unkeyed(kanban_home):
    a, b = _agent_create(), _agent_create()
    with connect_closing() as conn:
        keys = {r[0] for r in conn.execute("SELECT idempotency_key FROM tasks")}
    assert a != b and keys == {None}


async def _slash(text, message_id, chat_id="chat1"):
    from gateway.config import Platform
    # The mixin, not GatewayRunner: importing gateway.run settles interrupted updates against the
    # live checkout's git dir, which the real-home tripwire refuses from a worktree.
    from gateway.slash_commands import GatewaySlashCommandsMixin as Runner

    runner = object.__new__(Runner)

    async def no_subscribe(*_a, **_k):
        return False

    runner._kanban_auto_subscribe = no_subscribe
    source = SimpleNamespace(platform=Platform.TELEGRAM, chat_id=chat_id, message_id=None)
    event = SimpleNamespace(text=text, source=source, message_id=message_id)
    return await Runner._handle_kanban_command(runner, event)


@pytest.mark.asyncio
async def test_replayed_slash_create_returns_the_first_card(kanban_home):
    first = await _slash('/kanban create "hello" --assignee alice', "462")
    again = await _slash('/kanban create "hello" --assignee alice', "462")
    other = await _slash('/kanban create "hello" --assignee alice', "463")
    ids = [out.split()[1] for out in (first, again, other)]
    assert ids[0] == ids[1] and ids[2] != ids[0] and _count() == 2


def test_key_format():
    key = kb.derive_idempotency_key("webhook", "d-1", "T", "B")
    assert key.startswith("webhook:") and key == kb.derive_idempotency_key("webhook", "d-1", " T ", "B\n")
    assert key != kb.derive_idempotency_key("relay", "d-1", "T", "B")
    assert kb.derive_idempotency_key("cron", None, "T") == kb.derive_idempotency_key("cron", "", "T", "")


def test_turn_without_a_message_id_never_dedupes_onto_an_old_card(kanban_home):
    """Goal continuations and wake turns carry no message id. A later identical request, even
    in the same chat and after the first card is done, must get a NEW card, not the old one."""
    with _inbound("telegram", None, chat_id="chat-A"):
        first = _agent_create(title="Run the regression suite", body="", assignee="qa")
    with connect_closing() as conn:
        conn.execute("UPDATE tasks SET status='done' WHERE id=?", (first,))
        conn.commit()
    with _inbound("telegram", None, chat_id="chat-B"):
        other_chat = _agent_create(title="Run the regression suite", body="", assignee="qa")
    with _inbound("telegram", None, chat_id="chat-A"):
        later = _agent_create(title="Run the regression suite", body="", assignee="qa")
    assert len({first, other_chat, later}) == 3 and _count() == 3


@pytest.mark.asyncio
async def test_slash_create_without_a_message_id_is_not_merged(kanban_home):
    a = await _slash('/kanban create "weekly report" --assignee bob', None, chat_id="chat-A")
    b = await _slash('/kanban create "weekly report" --assignee bob', None, chat_id="chat-B")
    assert a.split()[1] != b.split()[1] and _count() == 2


@pytest.mark.asyncio
async def test_slash_create_tolerates_an_event_without_message_id_attribute(kanban_home):
    """Adapters and test doubles may hand over an event with no message_id attribute at all."""
    from gateway.config import Platform
    from gateway.slash_commands import GatewaySlashCommandsMixin as Runner

    runner = object.__new__(Runner)

    async def no_subscribe(*_a, **_k):
        return False

    runner._kanban_auto_subscribe = no_subscribe
    event = SimpleNamespace(text='/kanban create "x" --assignee bob',
                            source=SimpleNamespace(platform=Platform.TELEGRAM, chat_id="c"))
    out = await Runner._handle_kanban_command(runner, event)
    assert out.startswith("Created ") and _count() == 1
