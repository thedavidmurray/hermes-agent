"""Regression: a state.db write-lock timeout names the process holding the lock.

Before, ``database is locked (another Hermes process held the state.db write lock for over 60s)``
identified the victim only; every Hermes process has the DB open, so the descriptor scan could not
single out the writer. ``/proc/locks`` can.
"""

import io
import logging
import os
import sqlite3
import subprocess
import sys
import textwrap
import time

import pytest

from persistence.sqlite._state.lockowners import (
    format_holder_summary,
    log_write_lock_holders,
    parse_proc_locks,
    state_db_write_lock_holders,
)


def test_parse_proc_locks_keeps_only_write_locks_on_our_inodes_and_decodes_the_wal_write_byte():
    inodes = {(os.makedev(0x103, 0x02), 4194737): "-shm", (os.makedev(0x103, 0x02), 4228330): ""}
    text = textwrap.dedent("""\
        1: POSIX  ADVISORY  WRITE 594094 103:02:4194737 120 120
        2: POSIX  ADVISORY  READ 594094 103:02:4194737 125 125
        3: POSIX  ADVISORY  READ 99493 103:02:4194737 128 128
        4: OFDLCK ADVISORY  WRITE -1 103:02:4228330 1073741825 1073741825
        5: POSIX  ADVISORY  WRITE 4242 103:02:99999 120 120
        6: -> POSIX  ADVISORY  WRITE 777 103:02:4194737 120 120
    """)
    assert parse_proc_locks(text, inodes) == [
        (594094, "WAL write", "-shm"),
        (-1, "RESERVED", ""),
    ]


@pytest.mark.platforms("linux")
def test_holder_skipped_by_one_proc_locks_pass_is_still_named(tmp_path, monkeypatch):
    """/proc/locks is served over several read()s, so churn elsewhere can skip an entry in one pass."""
    from persistence.sqlite._state import lockowners as lockowners_module

    db = tmp_path / "state.db"
    db.write_bytes(b"")
    st = os.stat(db)
    held = (f"1: POSIX  ADVISORY  WRITE {os.getpid()} "
            f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino} 1073741825 1073741825\n")
    passes = iter(["", held, ""])
    monkeypatch.setattr(lockowners_module, "open", lambda *a, **k: io.StringIO(next(passes)), raising=False)
    lines = state_db_write_lock_holders(db)
    assert len(lines) == 1 and f"PID {os.getpid()} " in lines[0] and "RESERVED" in lines[0], lines


@pytest.mark.platforms("linux")
def test_live_writer_in_another_process_is_named_by_pid(tmp_path):
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=wal")
    conn.execute("CREATE TABLE t(x)")
    conn.commit()
    conn.close()

    holder = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(f"""
            import sqlite3, sys, time
            c = sqlite3.connect({str(db)!r}, isolation_level=None)
            c.execute("BEGIN IMMEDIATE")
            c.execute("INSERT INTO t VALUES (1)")
            print("held", flush=True)
            time.sleep(30)
        """)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        deadline = time.monotonic() + 5
        lines = []
        while time.monotonic() < deadline:
            lines = state_db_write_lock_holders(db)
            if lines:
                break
            time.sleep(0.05)
        assert any(f"PID {holder.pid} " in line and "WAL write" in line for line in lines), lines
    finally:
        holder.kill()
        holder.wait()
    assert state_db_write_lock_holders(db) == []


# ── macOS / non-Linux platform tests ───────────────────────────────────────────


def test_non_linux_returns_telemetry_unavailable(tmp_path, monkeypatch):
    """On non-Linux platforms, state_db_write_lock_holders returns a telemetry-unavailable note."""
    import persistence.sqlite._state.lockowners as lockowners_module

    # Force non-Linux platform
    monkeypatch.setattr(sys, "platform", "darwin")
    # Mock lsof to return no holders
    monkeypatch.setattr(lockowners_module, "_lsof_holders", lambda *a, **k: [])

    db = tmp_path / "state.db"
    db.write_bytes(b"")

    lines = state_db_write_lock_holders(db)
    assert len(lines) == 1
    assert "cross-process holder telemetry unavailable on this platform" in lines[0]


def test_in_process_holder_is_attributed(tmp_path, monkeypatch):
    """In-process writer mutex holder is named in the holder list on macOS."""
    import persistence.sqlite._state.lockowners as lockowners_module
    from persistence.sqlite._state import write as write_module

    monkeypatch.setattr(sys, "platform", "darwin")
    # Mock lsof to return no holders
    monkeypatch.setattr(lockowners_module, "_lsof_holders", lambda *a, **k: [])

    db = tmp_path / "state.db"
    db.write_bytes(b"")

    # Register an in-process holder
    site = (compile("def test(): pass", "<test>", "exec"), compile("def cb(): pass", "<test>", "exec"))
    write_module.register_writer_owner(str(db), "TestThread", site, time.monotonic() - 2.5)

    try:
        lines = state_db_write_lock_holders(db)
        # Should have in-process holder line
        assert any("in-process:" in line and "TestThread" in line and "held for 2.5" in line for line in lines), lines
    finally:
        write_module.unregister_writer_owner(str(db))


def test_format_holder_summary_includes_in_process_holder(tmp_path, monkeypatch):
    """format_holder_summary includes in-process holder in the error message."""
    import persistence.sqlite._state.lockowners as lockowners_module
    from persistence.sqlite._state import write as write_module

    monkeypatch.setattr(sys, "platform", "darwin")
    # Mock lsof to return no holders
    monkeypatch.setattr(lockowners_module, "_lsof_holders", lambda *a, **k: [])

    db = tmp_path / "state.db"
    db.write_bytes(b"")

    site = (compile("def test(): pass", "<test>", "exec"), compile("def cb(): pass", "<test>", "exec"))
    write_module.register_writer_owner(str(db), "WorkerThread", site, time.monotonic() - 1.5)

    try:
        summary = format_holder_summary(db, 60.0)
        assert "write lock busy for 60s" in summary
        assert "holder: in-process thread 'WorkerThread'" in summary
    finally:
        write_module.unregister_writer_owner(str(db))


def test_format_holder_summary_unknown_when_no_holders(tmp_path, monkeypatch):
    """format_holder_summary says 'holder: unknown' when no holders detected."""
    import persistence.sqlite._state.lockowners as lockowners_module

    monkeypatch.setattr(sys, "platform", "darwin")
    # Mock lsof to return no holders
    monkeypatch.setattr(lockowners_module, "_lsof_holders", lambda *a, **k: [])

    db = tmp_path / "state.db"
    db.write_bytes(b"")

    summary = format_holder_summary(db, 30.0)
    assert summary == "write lock busy for 30s (holder: cross-process holder telemetry unavailable on this platform (no holders detected via lsof))"


def test_log_write_lock_holders_non_linux_does_not_say_holder_released(tmp_path, monkeypatch, caplog):
    """log_write_lock_holders on non-Linux never says 'holder released just before it'."""
    import persistence.sqlite._state.lockowners as lockowners_module

    monkeypatch.setattr(sys, "platform", "darwin")
    # Mock lsof to return no holders
    monkeypatch.setattr(lockowners_module, "_lsof_holders", lambda *a, **k: [])

    db = tmp_path / "state.db"
    db.write_bytes(b"")

    with caplog.at_level(logging.WARNING, logger="hermes_state_lockowners"):
        log_write_lock_holders(db, 10.0)

    # Check the log message
    assert len(caplog.records) == 1
    msg = caplog.records[0].message
    assert "holder released just before it" not in msg
    assert "cross-process holder telemetry unavailable on this platform" in msg


def test_format_holder_summary_current_pid_only_no_another_process_assertion(tmp_path, monkeypatch):
    """format_holder_summary does not assert 'another Hermes process' when only current pid has file open."""
    import persistence.sqlite._state.lockowners as lockowners_module

    monkeypatch.setattr(sys, "platform", "darwin")
    # Mock lsof to return only current pid
    import os
    monkeypatch.setattr(lockowners_module, "_lsof_holders", lambda *a, **k: [(os.getpid(), "current process")])

    db = tmp_path / "state.db"
    db.write_bytes(b"")

    summary = format_holder_summary(db, 45.0)
    # Should not contain "another Hermes process"
    assert "another Hermes process" not in summary
    # Should contain the new format
    assert "write lock busy for 45s" in summary
    assert "holder:" in summary
    # Should show the current pid as holder
    assert f"PID {os.getpid()}" in summary
    assert "current process" in summary


def test_write_give_up_scans_holders_once(tmp_path, monkeypatch):
    """A writer that exhausts its patience runs ONE holder scan, shared by the log line and the
    error: on macOS each scan is an lsof subprocess that delays the error past the patience, and a
    deadline-bound caller (the turn lease) budgets for exactly one."""
    from persistence.sqlite import _holder
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder

    handle = open_persistence(profile_scope(home=tmp_path))
    holder = raw_holder(handle)
    scans = []
    monkeypatch.setattr(_holder, "state_db_write_lock_holders", lambda path: scans.append(path) or ["PID 1 (x) has state.db open"])
    monkeypatch.setattr(
        "persistence.sqlite._state.lockowners.state_db_write_lock_holders",
        lambda path: pytest.fail("the give-up path scanned holders a second time"),
    )
    blocker = sqlite3.connect(tmp_path / "state.db", timeout=0)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(sqlite3.OperationalError, match=r"holder: PID 1 \(x\) \(open\) state.db"):
            holder._execute_write(lambda conn: conn.execute("SELECT 1"), patience_s=0.2)
    finally:
        blocker.rollback()
        blocker.close()
        handle.close()
    assert len(scans) == 1
