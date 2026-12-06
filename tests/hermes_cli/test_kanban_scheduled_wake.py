"""Timed schedules wake through the normal dependency-gated unblock path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from hermes_cli import kanban as cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli import kanban_output as output


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with kbc.connect_closing() as db:
        yield db


def command(*args):
    parser = argparse.ArgumentParser()
    cli.build_parser(parser.add_subparsers(dest="command"))
    return cli.kanban_command(parser.parse_args(["kanban", *args]))


def test_dispatch_wakes_due_only_and_regates_parents(conn, monkeypatch):
    monkeypatch.setattr(kb.time, "time", lambda: 2_000_000_000)
    parent = kb.create_task(conn, title="unfinished parent")
    due = kb.create_task(conn, title="due")
    child = kb.create_task(conn, title="due child", parents=[parent])
    future = kb.create_task(conn, title="future")
    legacy = kb.create_task(conn, title="no timer")
    for tid, wake in [(due, 2_000_000_000), (child, 1_999_999_999),
                      (future, 2_000_000_001), (legacy, None)]:
        assert kb.schedule_task(conn, tid, reason="later", wake_at=wake)
    # Waking is bookkeeping, even when spawning is completely capped.
    result = dispatch.dispatch_once(conn, max_spawn=0, spawn_fn=lambda *_: pytest.fail("spawned"))
    assert set(result.woken) == {due, child}
    assert kb.get_task(conn, due).status == "ready"
    assert kb.get_task(conn, child).status == "todo"
    assert kb.get_task(conn, future).status == "scheduled"
    assert kb.get_task(conn, legacy).status == "scheduled"
    assert kb.get_task(conn, due).wake_at is None
    events = kb.list_events(conn, due)
    assert next(e for e in events if e.kind == "scheduled").payload == {
        "reason": "later", "wake_at": 2_000_000_000,
    }
    assert next(e for e in events if e.kind == "woken").payload == {
        "wake_at": 2_000_000_000, "status": "ready",
    }
    assert dispatch.dispatch_once(conn, max_spawn=0).woken == []
    assert len([e for e in kb.list_events(conn, due) if e.kind == "woken"]) == 1


def test_due_card_can_spawn_in_the_same_tick(conn, monkeypatch, all_assignees_spawnable):
    tid = kb.create_task(conn, title="wake and dispatch", assignee="timer-worker")
    assert kb.schedule_task(conn, tid, wake_at=1)
    seen = []
    result = dispatch.dispatch_once(
        conn, max_spawn=1, spawn_fn=lambda task, workspace, **kw: seen.append(task.id),
    )
    assert result.woken == [tid]
    assert seen == [tid]
    assert kb.get_task(conn, tid).status == "running"


def test_manual_unblock_and_untimed_reschedule_clear_deadline(conn):
    tid = kb.create_task(conn, title="reschedule")
    assert kb.schedule_task(conn, tid, wake_at=2_000_000_000)
    assert kb.unblock_task(conn, tid)
    assert kb.get_task(conn, tid).wake_at is None
    assert kb.schedule_task(conn, tid)
    assert kb.wake_due_tasks(conn, now=2_000_000_001) == []
    assert kb.get_task(conn, tid).status == "scheduled"


def test_wake_rolls_back_transition_if_audit_event_fails(conn, monkeypatch):
    tid = kb.create_task(conn, title="atomic wake")
    assert kb.schedule_task(conn, tid, wake_at=1)
    original = kb._append_event

    def fail_woken(db, task_id, kind, *args, **kwargs):
        if kind == "woken":
            raise RuntimeError("audit write failed")
        return original(db, task_id, kind, *args, **kwargs)

    monkeypatch.setattr(kb, "_append_event", fail_woken)
    with pytest.raises(RuntimeError, match="audit write failed"):
        kb.wake_due_tasks(conn, now=2)
    assert kb.get_task(conn, tid).status == "scheduled"
    assert kb.get_task(conn, tid).wake_at == 1
    assert not [e for e in kb.list_events(conn, tid) if e.kind in {"woken", "unblocked"}]
    monkeypatch.setattr(kb, "_append_event", original)
    assert kb.wake_due_tasks(conn, now=2) == [tid]


def test_schedule_with_stale_run_cannot_replace_deadline(conn):
    tid = kb.create_task(conn, title="run guarded")
    assert kb.schedule_task(conn, tid, wake_at=100)
    assert not kb.schedule_task(conn, tid, wake_at=200, expected_run_id=999999)
    assert kb.get_task(conn, tid).wake_at == 100


@pytest.mark.parametrize(("raw", "expected"), [
    ("+2m", 120), ("+2h", 7200), ("+2d", 172800), ("+0m", 0),
])
def test_cli_relative_time_uses_one_epoch(conn, monkeypatch, raw, expected):
    monkeypatch.setattr(cli.time, "time", lambda: 2_000_000_000)
    tid = kb.create_task(conn, title="relative")
    assert command("schedule", tid, "--wake-at", raw) == 0
    assert kb.get_task(conn, tid).wake_at == 2_000_000_000 + expected


@pytest.mark.parametrize("raw", ["2033-05-18T03:33:20Z", "2033-05-17T20:33:20-07:00"])
def test_cli_absolute_and_list_output(conn, capsys, raw):
    tid = kb.create_task(conn, title="absolute")
    legacy = kb.create_task(conn, title="legacy")
    assert command("schedule", tid, "--wake-at", raw) == 0
    assert command("schedule", legacy) == 0
    assert kb.get_task(conn, tid).wake_at == 2_000_000_000
    capsys.readouterr()
    assert command("list", "--status", "scheduled") == 0
    text = capsys.readouterr().out
    assert "wake_at=2033-05-18T03:33:20Z" in text
    assert "wake_at=none" in text
    assert command("list", "--status", "scheduled", "--json") == 0
    rows = {r["id"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows[tid]["wake_at"] == 2_000_000_000
    assert rows[legacy]["wake_at"] is None
    assert output._task_to_dict(kb.get_task(conn, tid))["wake_at"] == 2_000_000_000


@pytest.mark.parametrize("raw", ["tomorrow", "+2w", "-2h", "+1.5h", "2033-05-18",
                                  "2033-05-18T03:33:20", "+999999999999999999999999d"])
def test_invalid_cli_deadline_is_nonmutating(conn, raw):
    tid = kb.create_task(conn, title="bad deadline")
    assert command("schedule", tid, "--wake-at", raw) != 0
    assert kb.get_task(conn, tid).status == "ready"
    assert not [e for e in kb.list_events(conn, tid) if e.kind == "scheduled"]


@pytest.mark.parametrize("wake", [True, 1.5, "2000000000", -1, 2**63])
def test_db_rejects_invalid_deadline_before_mutation(conn, wake):
    tid = kb.create_task(conn, title="invalid")
    with pytest.raises(ValueError):
        kb.schedule_task(conn, tid, wake_at=wake)
    assert kb.get_task(conn, tid).status == "ready"


def test_legacy_migration_is_idempotent_and_preserves_null_schedules(conn):
    tid = kb.create_task(conn, title="legacy row")
    assert kb.schedule_task(conn, tid)
    conn.execute("DROP INDEX IF EXISTS idx_tasks_scheduled_wake")
    conn.execute("ALTER TABLE tasks DROP COLUMN wake_at")
    kbc._migrate_add_optional_columns(conn)
    kbc._migrate_add_optional_columns(conn)
    columns = list(conn.execute("PRAGMA table_info(tasks)"))
    assert len([r for r in columns if r["name"] == "wake_at"]) == 1
    assert kb.get_task(conn, tid).wake_at is None
    assert kb.wake_due_tasks(conn, now=2_000_000_000) == []
    assert kb.get_task(conn, tid).status == "scheduled"
