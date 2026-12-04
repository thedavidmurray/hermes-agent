"""Idempotent card creation: one key, one card, even under concurrent creates (Pi Durable Gap 3)."""
from __future__ import annotations

import multiprocessing as mp
import os

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    kb.init_db()
    return home


def test_same_key_returns_existing_card(kanban_home):
    with connect_closing() as conn:
        a = kb.create_task(conn, title="first", idempotency_key="webhook:evt-1")
        b = kb.create_task(conn, title="first again", idempotency_key="webhook:evt-1")
        c = kb.create_task(conn, title="other", idempotency_key="webhook:evt-2")
        n = conn.execute("SELECT count(*) FROM tasks").fetchone()[0]
    assert a == b and c != a and n == 2


def test_no_key_never_dedupes(kanban_home):
    with connect_closing() as conn:
        a = kb.create_task(conn, title="same")
        b = kb.create_task(conn, title="same")
    assert a != b


def test_archived_key_is_reusable(kanban_home):
    with connect_closing() as conn:
        a = kb.create_task(conn, title="x", idempotency_key="k")
        conn.execute("UPDATE tasks SET status='archived' WHERE id=?", (a,))
        conn.commit()
        b = kb.create_task(conn, title="x", idempotency_key="k")
    assert a != b


def _create(home, key, barrier, out):
    os.environ["HERMES_HOME"] = home
    barrier.wait()
    with connect_closing() as conn:
        out.put(kb.create_task(conn, title="race", idempotency_key=key))


def test_concurrent_creates_with_one_key_make_one_card(kanban_home):
    ctx = mp.get_context("spawn")
    n = 6
    barrier, out = ctx.Barrier(n), ctx.Queue()
    procs = [ctx.Process(target=_create, args=(str(kanban_home), "relay:msg-42", barrier, out)) for _ in range(n)]
    for p in procs:
        p.start()
    ids = {out.get(timeout=60) for _ in procs}
    for p in procs:
        p.join(timeout=60)
    with connect_closing() as conn:
        count = conn.execute("SELECT count(*) FROM tasks WHERE idempotency_key='relay:msg-42'").fetchone()[0]
    assert count == 1 and len(ids) == 1


def test_check_inside_write_lock_catches_a_card_inserted_after_the_fast_path(kanban_home, monkeypatch):
    """Deterministic race: another writer inserts the key between the unlocked fast-path
    lookup and BEGIN IMMEDIATE. The locked re-check must return that card."""
    with connect_closing() as conn:
        winner = kb.create_task(conn, title="winner", idempotency_key="cron:job1:1796400000")
        real = kb._find_by_idempotency_key
        calls = []

        def miss_once(c, key):
            calls.append(key)
            return None if len(calls) == 1 else real(c, key)

        monkeypatch.setattr(kb, "_find_by_idempotency_key", miss_once)
        loser = kb.create_task(conn, title="loser", idempotency_key="cron:job1:1796400000")
        n = conn.execute("SELECT count(*) FROM tasks").fetchone()[0]
    assert loser == winner and n == 1 and len(calls) == 2
