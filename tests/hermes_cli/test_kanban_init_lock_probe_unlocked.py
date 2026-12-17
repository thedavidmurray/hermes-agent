"""The healthy-path integrity probe must run OUTSIDE the cross-process init lock.

On a large board integrity_check takes seconds; running it under the flock
serialized every fresh process and pushed bursts past the 10s acquire deadline
("kanban init lock ... not acquired within 10s", edgeless t_cae95adc).
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def initialized_db(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    conn = kbc.connect(db_path=db_path)
    conn.close()
    # Simulate a fresh process: forget this process's init cache.
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kbc._INITIALIZED_FILES.pop(str(db_path.resolve()), None)
    assert kbc._header_says_wal(db_path)
    return db_path


def _instrument(monkeypatch):
    state = {"held": False, "probes_under_lock": 0, "probes_unlocked": 0}
    real_lock = kbc._cross_process_init_lock
    real_probe = kbc._probe_integrity

    @contextlib.contextmanager
    def lock(path):
        with real_lock(path):
            state["held"] = True
            try:
                yield
            finally:
                state["held"] = False

    def probe(path):
        state["probes_under_lock" if state["held"] else "probes_unlocked"] += 1
        return real_probe(path)

    monkeypatch.setattr(kbc, "_cross_process_init_lock", lock)
    monkeypatch.setattr(kbc, "_probe_integrity", probe)
    return state


def test_healthy_probe_runs_outside_init_lock(initialized_db, monkeypatch):
    state = _instrument(monkeypatch)
    conn = kbc.connect(db_path=initialized_db)
    try:
        assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0
    finally:
        conn.close()
    assert state["probes_unlocked"] == 1
    assert state["probes_under_lock"] == 0


def test_unhealthy_precheck_falls_back_to_locked_guard(initialized_db, monkeypatch):
    state = _instrument(monkeypatch)
    monkeypatch.setattr(kbc, "_precheck_healthy_unlocked", lambda path: False)
    conn = kbc.connect(db_path=initialized_db)
    conn.close()
    assert state["probes_under_lock"] == 1
