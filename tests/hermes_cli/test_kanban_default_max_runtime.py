"""Board-level default per-attempt runtime bound + orphan run closing.

``kanban.default_max_runtime_seconds`` (7200 on edgeless) bounds an attempt whose
card sets no ``max_runtime_seconds`` of its own, so one non-converging worker
cannot hold a host dispatch slot for hours. The bound is stamped on the
``task_runs`` row, not on ``tasks``, so the card stays visibly unset and a config
change applies from the next attempt. Goal-mode cards are exempt (bounded by
``goal_max_turns``) and an explicit per-card value always wins.

Companion fix in the same change set: ``task_runs`` rows left ``running`` for a
task that already finished (``done``/``archived``) are closed as ``reclaimed``;
a run belonging to a genuinely running task is never touched.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn(spawns: list):
    def spawn(task, workspace, board=None):
        spawns.append(task.id)
        return os.getpid()
    return spawn


def _run_row(conn: sqlite3.Connection, task_id: str) -> sqlite3.Row:
    return conn.execute(
        "SELECT * FROM task_runs WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
        (task_id,),
    ).fetchone()


# ---------------------------------------------------------------------------
# A. NULL limit + non-goal + board default -> the attempt row carries the default
# ---------------------------------------------------------------------------

def test_board_default_is_stamped_on_the_attempt_row(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no bound of its own", assignee="worker")
        spawns: list = []
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn(spawns), max_in_progress=2,
            default_max_runtime_seconds=7200,
        )

        assert res.spawned and res.spawned[0][0] == tid
        assert _run_row(conn, tid)["max_runtime_seconds"] == 7200
        # The card keeps its own field unset so a later config change applies.
        assert kb.get_task(conn, tid).max_runtime_seconds is None


def test_board_default_reaches_the_worker_prompt(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="paces itself", assignee="worker")
        kb.claim_task(conn, tid, default_max_runtime_seconds=7200)
        context = kb.build_worker_context(conn, tid)
        assert "Max runtime: 7200s (board default)" in context


def test_claim_default_is_idempotent_across_attempts(kanban_home):
    """A changed default lands on the NEXT attempt; earlier rows keep their value."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="retry me", assignee="worker")
        kb.claim_task(conn, tid, default_max_runtime_seconds=7200)
        first = _run_row(conn, tid)["id"]
        # Put the card back in the queue the way a killed/abandoned attempt does.
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET status = 'failed', outcome = 'failed', ended_at = ? "
                "WHERE id = ?", (int(time.time()), first),
            )
            conn.execute(
                "UPDATE tasks SET status = 'ready', claim_lock = NULL, claim_expires = NULL, "
                "current_run_id = NULL WHERE id = ?", (tid,),
            )
        assert kb.claim_task(conn, tid, default_max_runtime_seconds=100) is not None
        second = _run_row(conn, tid)["id"]
        assert second != first
        row = conn.execute(
            "SELECT max_runtime_seconds FROM task_runs WHERE id = ?", (first,)
        ).fetchone()
        assert row["max_runtime_seconds"] == 7200
        assert _run_row(conn, tid)["max_runtime_seconds"] == 100


# ---------------------------------------------------------------------------
# B. Synthetic non-converging worker is killed under the default
# ---------------------------------------------------------------------------

def test_enforce_kills_attempt_running_on_the_board_default(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    killed = []

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="non-converging", assignee="worker")
        kb.claim_task(conn, tid, default_max_runtime_seconds=5)
        assert _run_row(conn, tid)["max_runtime_seconds"] == 5

        kbd._set_worker_pid(conn, tid, os.getpid())
        started = int(time.time()) - 30
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET started_at = ? WHERE id = ?", (started, tid))
            conn.execute(
                "UPDATE task_runs SET started_at = ? "
                "WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
                (started, tid),
            )

        timed_out = kbd.enforce_max_runtime(
            conn, signal_fn=lambda pid, sig: killed.append((pid, sig)),
        )

        assert timed_out == [tid]
        assert killed and killed[0] == (os.getpid(), 15)
        assert kb.get_task(conn, tid).status == "ready"
        event = next(e for e in kb.list_events(conn, tid) if e.kind == "timed_out")
        assert event.payload["limit_seconds"] == 5
        assert event.payload["limit_origin"] == "board_default"
        assert event.payload["retry_status"] == "ready"
        # The run row is where the kill reason (and its provenance) is durable.
        run = conn.execute(
            "SELECT * FROM task_runs ORDER BY id DESC LIMIT 1").fetchone()
        assert run["outcome"] == "timed_out" and run["max_runtime_seconds"] == 5
        assert "board default" in run["error"]


@pytest.mark.parametrize("card_limit,board_default,goal", [
    (20000, 7200, False),   # card bound above a configured default
    (20000, None, False),   # no board default exists at all
    (5, 7200, True),        # goal-mode card with its own bound
])
def test_enforce_never_calls_a_card_bound_the_board_default(
    kanban_home, monkeypatch, card_limit, board_default, goal,
):
    """The run row is stamped for card bounds too, so only ``tasks`` proves the origin.

    A run-row value used to be read as "the card is unset", which mislabelled every
    explicitly-bounded card (including one on a board with no default configured).
    """
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    killed = []

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="card knows its own limit", assignee="worker",
            max_runtime_seconds=card_limit, goal_mode=goal,
        )
        kb.claim_task(conn, tid, default_max_runtime_seconds=board_default)
        run_id = _run_row(conn, tid)["id"]
        assert _run_row(conn, tid)["max_runtime_seconds"] == card_limit

        kbd._set_worker_pid(conn, tid, os.getpid())
        started = int(time.time()) - (card_limit + 10)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET started_at = ? WHERE id = ?", (started, tid))
            conn.execute("UPDATE task_runs SET started_at = ? WHERE id = ?", (started, run_id))

        timed_out = kbd.enforce_max_runtime(
            conn, signal_fn=lambda pid, sig: killed.append((pid, sig)),
        )

        assert timed_out == [tid]
        # Kill path unchanged: SIGTERM, then the breaker's bookkeeping.
        assert killed == [(os.getpid(), 15)]
        run = conn.execute("SELECT * FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        assert run["outcome"] == "timed_out" and run["max_runtime_seconds"] == card_limit
        # Exact elapsed second depends on the wall clock, the provenance does not.
        assert re.fullmatch(
            rf"elapsed \d+s > limit {card_limit}s", run["error"] or ""
        ), f"card bound mislabelled: {run['error']!r}"
        assert "(board default)" not in run["error"]
        assert json.loads(run["metadata"])["limit_origin"] == "task"
        event = next(e for e in kb.list_events(conn, tid) if e.kind == "timed_out")
        assert event.payload["limit_origin"] == "task"
        assert event.payload["limit_seconds"] == card_limit
        # The card's own field was never overwritten by the attempt's bound.
        assert kb.get_task(conn, tid).max_runtime_seconds == card_limit


def test_no_default_means_no_kill(kanban_home, monkeypatch):
    """Absent/0 default keeps today's behaviour: an unbounded attempt is not killed."""
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="unbounded", assignee="worker")
        kb.claim_task(conn, tid, default_max_runtime_seconds=None)
        kbd._set_worker_pid(conn, tid, os.getpid())
        started = int(time.time()) - 30
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET started_at = ? WHERE id = ?", (started, tid))
            conn.execute(
                "UPDATE task_runs SET started_at = ? "
                "WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
                (started, tid),
            )
        assert kbd.enforce_max_runtime(conn, signal_fn=lambda *_: None) == []
        assert kb.get_task(conn, tid).status == "running"


# ---------------------------------------------------------------------------
# C. Explicit card value wins; goal-mode cards are exempt
# ---------------------------------------------------------------------------

def test_explicit_limit_above_the_default_wins(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="needs 5h", assignee="worker", max_runtime_seconds=20000,
        )
        kb.claim_task(conn, tid, default_max_runtime_seconds=7200)
        assert _run_row(conn, tid)["max_runtime_seconds"] == 20000
        assert "Max runtime: 20000s" in kb.build_worker_context(conn, tid)
        assert "board default" not in kb.build_worker_context(conn, tid)


def test_explicit_limit_below_the_default_wins(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="short leash", assignee="worker", max_runtime_seconds=60,
        )
        kb.claim_task(conn, tid, default_max_runtime_seconds=7200)
        assert _run_row(conn, tid)["max_runtime_seconds"] == 60


def test_goal_mode_card_is_exempt(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="goal loop", assignee="worker", goal_mode=True)
        kb.claim_task(conn, tid, default_max_runtime_seconds=7200)
        assert _run_row(conn, tid)["max_runtime_seconds"] is None
        assert "Max runtime" not in kb.build_worker_context(conn, tid)


def test_goal_mode_card_keeps_its_explicit_limit(kanban_home):
    """Exemption is about the default, not about ignoring an explicit value."""
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="goal with a cap", assignee="worker",
            goal_mode=True, max_runtime_seconds=900,
        )
        kb.claim_task(conn, tid, default_max_runtime_seconds=7200)
        assert _run_row(conn, tid)["max_runtime_seconds"] == 900


# ---------------------------------------------------------------------------
# D. Orphan running runs are closed; live runs are not touched
# ---------------------------------------------------------------------------

def _seed_orphan_run(conn: sqlite3.Connection, task_id: str) -> int:
    """Leave an open run behind, the way a SIGKILLed worker does."""
    with kb.write_txn(conn):
        cur = conn.execute(
            "INSERT INTO task_runs (task_id, status, started_at) VALUES (?, 'running', ?)",
            (task_id, int(time.time()) - 600),
        )
        run_id = int(cur.lastrowid)
        conn.execute("UPDATE tasks SET current_run_id = ? WHERE id = ?", (run_id, task_id))
    return run_id


def test_orphan_run_on_done_task_is_reclaimed(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="finished", assignee="worker")
        orphan = _seed_orphan_run(conn, tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (tid,))

        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn([]))

        assert res.closed_orphan_runs == [orphan]
        row = conn.execute("SELECT * FROM task_runs WHERE id = ?", (orphan,)).fetchone()
        assert (row["status"], row["outcome"]) == ("reclaimed", "reclaimed")
        assert row["ended_at"] is not None
        assert "orphaned run" in row["error"]
        assert conn.execute(
            "SELECT current_run_id FROM tasks WHERE id = ?", (tid,)
        ).fetchone()["current_run_id"] is None
        assert any(e.kind == "run_reclaimed" for e in kb.list_events(conn, tid))


def test_orphan_run_on_archived_task_is_reclaimed(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="archived", assignee="worker")
        orphan = _seed_orphan_run(conn, tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'archived' WHERE id = ?", (tid,))
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn([]))
        assert res.closed_orphan_runs == [orphan]


def test_running_task_keeps_its_open_run(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="still working", assignee="worker")
        live = _seed_orphan_run(conn, tid)
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn([]))
        assert res.closed_orphan_runs == []
        row = conn.execute("SELECT * FROM task_runs WHERE id = ?", (live,)).fetchone()
        assert (row["status"], row["ended_at"]) == ("running", None)


# ---------------------------------------------------------------------------
# E. Gateway settings: the key is read, invalid values fall back with a warning
# ---------------------------------------------------------------------------

def _settings_for(monkeypatch, kanban_cfg: dict):
    """Resolve the dispatcher settings for one ``kanban`` config block."""
    from gateway import kanban_watchers_dispatcher as kwd
    return kwd._resolve_dispatcher_settings(kanban_cfg, kbd)


def test_gateway_reads_the_default_bound(monkeypatch):
    monkeypatch.setattr(kbd, "resolve_max_in_progress", lambda explicit=None: explicit)
    settings = _settings_for(monkeypatch, {"default_max_runtime_seconds": 7200})
    assert settings.default_max_runtime_seconds == 7200


@pytest.mark.parametrize("raw", [None, 0, "0", "", -5, "abc", True])
def test_gateway_treats_absent_zero_and_invalid_as_no_default(monkeypatch, raw):
    monkeypatch.setattr(kbd, "resolve_max_in_progress", lambda explicit=None: explicit)
    cfg = {} if raw is None else {"default_max_runtime_seconds": raw}
    settings = _settings_for(monkeypatch, cfg)
    assert settings.default_max_runtime_seconds is None


def test_gateway_warns_on_an_invalid_bound(monkeypatch, caplog):
    monkeypatch.setattr(kbd, "resolve_max_in_progress", lambda explicit=None: explicit)
    with caplog.at_level("WARNING"):
        _settings_for(monkeypatch, {"default_max_runtime_seconds": "soon"})
    assert "default_max_runtime_seconds" in caplog.text


def test_settings_flow_into_the_tick(kanban_home, monkeypatch):
    """The settings the gateway builds are handed to dispatch_once verbatim."""
    from gateway import kanban_watchers_dispatcher as kwd

    captured: dict = {}

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd, "dispatch_once", fake_dispatch_once)
    settings = kwd._DispatcherSettings(
        60.0, None, None, 2, 0, True, None, None, default_max_runtime_seconds=7200,
    )
    watcher = kwd._KanbanDispatcher(kb, settings)

    res = watcher.tick_once_for_board("default")

    assert isinstance(res, kb.DispatchResult)
    assert captured["default_max_runtime_seconds"] == 7200
    assert "interval" not in captured


@pytest.mark.parametrize(
    "raw", [7200, "7200", 0, "0", "", -5, "abc", True, False, None, 1.5],
)
def test_manual_readers_match_the_gateway(monkeypatch, raw):
    """``dispatch``/``claim`` must not read the key differently from the gateway.

    ``bool`` is an ``int`` subclass, so ``default_max_runtime_seconds: yes`` used to
    become a one-second bound on manually dispatched attempts while the gateway
    treated it as "no default" (rejected) and ``claim`` as absent.
    """
    from gateway import kanban_watchers_dispatcher as kwd
    from hermes_cli import config as cfgmod
    from hermes_cli import kanban as kcli
    from hermes_cli import kanban_ops as ko

    kanban_cfg = {} if raw is None else {"default_max_runtime_seconds": raw}
    monkeypatch.setattr(kbd, "resolve_max_in_progress", lambda explicit=None: explicit)
    monkeypatch.setattr(cfgmod, "load_config", lambda: {"kanban": dict(kanban_cfg)})
    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda: {"kanban": dict(kanban_cfg)})

    gateway = kwd._resolve_dispatcher_settings(dict(kanban_cfg), kbd).default_max_runtime_seconds
    assert ko._cmd_dispatch_config()["default_max_runtime_seconds"] == gateway
    assert kcli._default_max_runtime_seconds() == gateway
    if isinstance(raw, bool):
        assert gateway is None


def test_cli_claim_reads_the_same_key(monkeypatch):
    """A hand claim (control-plane lane, operator) gets the same bound as a dispatch."""
    from hermes_cli import kanban as kcli
    from hermes_cli import config as cfgmod

    monkeypatch.setattr(
        cfgmod, "load_config_readonly",
        lambda: {"kanban": {"default_max_runtime_seconds": 7200}},
    )
    assert kcli._default_max_runtime_seconds() == 7200

    for raw in (None, 0, -1, "abc", True):
        cfg = {} if raw is None else {"default_max_runtime_seconds": raw}
        monkeypatch.setattr(cfgmod, "load_config_readonly", lambda cfg=cfg: {"kanban": cfg})
        assert kcli._default_max_runtime_seconds() is None


def test_orphan_sweep_is_idempotent(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="finished twice", assignee="worker")
        orphan = _seed_orphan_run(conn, tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (tid,))
        assert kbd.close_orphan_runs(conn) == [orphan]
        ended = conn.execute(
            "SELECT ended_at FROM task_runs WHERE id = ?", (orphan,)
        ).fetchone()["ended_at"]
        assert kbd.close_orphan_runs(conn) == []
        assert conn.execute(
            "SELECT ended_at FROM task_runs WHERE id = ?", (orphan,)
        ).fetchone()["ended_at"] == ended
