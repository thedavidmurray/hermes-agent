"""Index-lock recovery must never steal a pre-existing/live writer's lock."""

import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import pytest

from agent.checkpoints import manager as cm


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "main.py").write_text("print('hello')\n")
    return root


def lock_for(index):
    return index.with_name(index.name + ".lock")


def make_lock(index, age=0):
    index.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_for(index)
    lock.touch()
    stamp = time.time() - age
    os.utime(lock, (stamp, stamp))
    return lock


def no_holders(monkeypatch):
    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        if Path(cmd[0]).name == "lsof":
            return subprocess.CompletedProcess(cmd, 1, "", "")
        return real_run(cmd, *args, **kwargs)

    real_which = shutil.which
    monkeypatch.setattr(cm.shutil, "which", lambda name, *a, **kw: "/fixture/lsof" if name == "lsof" else real_which(name, *a, **kw))
    monkeypatch.setattr(cm.subprocess, "run", run)
    return run


def test_timeout_removes_own_lock_and_next_checkpoint_succeeds(project, monkeypatch):
    run = no_holders(monkeypatch)
    failed = False
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))

    def timeout_once(cmd, *args, **kwargs):
        nonlocal failed
        if "add" in cmd and not failed:
            failed = True
            assert kwargs["env"]["GIT_INDEX_FILE"] == str(index)
            make_lock(index)
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(cm.subprocess, "run", timeout_once)
    mgr = cm.CheckpointManager(enabled=True)
    assert not mgr.ensure_checkpoint(str(project), "timeout")
    assert failed
    assert not lock_for(index).exists()
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(project), "retry")


def test_old_orphan_recovers_before_staging_once(project, monkeypatch, caplog):
    no_holders(monkeypatch)
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    lock = make_lock(index, age=4 * cm._GIT_TIMEOUT + 1)
    with caplog.at_level(logging.WARNING, logger=cm.__name__):
        assert cm.CheckpointManager(enabled=True).ensure_checkpoint(str(project), "recovered")
        cm._run_git(["ls-files"], cm._store_path(), str(project), index_file=index)
    assert not lock.exists()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and str(lock) in r.message]
    assert len(warnings) == 1


@pytest.mark.parametrize("age", [0, 4 * cm._GIT_TIMEOUT - 1, 4 * cm._GIT_TIMEOUT])
def test_recent_or_boundary_lock_preserved(project, monkeypatch, age):
    no_holders(monkeypatch)
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    lock = make_lock(index, age=age)
    now = lock.stat().st_mtime + age
    monkeypatch.setattr(cm.time, "time", lambda: now)
    assert not cm.CheckpointManager(enabled=True).ensure_checkpoint(str(project), "busy")
    assert lock.exists()


def test_timeout_does_not_remove_preexisting_recent_lock(project, monkeypatch):
    no_holders(monkeypatch)
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    lock = make_lock(index)

    def timeout(cmd, *args, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(cm.subprocess, "run", timeout)
    assert not cm._run_git(["add", "-A"], cm._store_path(), str(project), index_file=index)[0]
    assert lock.exists()


@pytest.mark.parametrize("probe", ["holder", "error", "timeout", "missing", "replaced"])
def test_stale_cleanup_fails_closed(project, monkeypatch, probe):
    real_run = subprocess.run
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    lock = make_lock(index, age=4 * cm._GIT_TIMEOUT + 1)
    real_which = shutil.which
    monkeypatch.setattr(cm.shutil, "which", lambda name, *a, **kw: (None if probe == "missing" else "/fixture/lsof") if name == "lsof" else real_which(name, *a, **kw))

    def run(cmd, *args, **kwargs):
        if Path(cmd[0]).name != "lsof":
            return real_run(cmd, *args, **kwargs)
        if probe == "holder":
            return subprocess.CompletedProcess(cmd, 0, "123\n", "")
        if probe == "error":
            return subprocess.CompletedProcess(cmd, 1, "", "permission denied")
        if probe == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        # Preserve the original inode until a different replacement is allocated.
        lock.rename(lock.with_suffix(".held"))
        lock.touch()
        return subprocess.CompletedProcess(cmd, 1, "", "")

    monkeypatch.setattr(cm.subprocess, "run", run)
    assert not cm.CheckpointManager(enabled=True).ensure_checkpoint(str(project), "busy")
    assert lock.exists()


def test_real_timeout_reaps_child_before_cleanup_and_retry(project, monkeypatch, tmp_path):
    if shutil.which("lsof") is None or os.name != "posix":
        pytest.skip("requires POSIX and lsof")
    store = cm._store_path()
    assert cm._init_store(store, str(project)) is None
    index = cm._index_path(store, cm._project_hash(str(project)))
    index.parent.mkdir(parents=True, exist_ok=True)
    fake_git = tmp_path / "slow-git"
    fake_git.write_text('#!/bin/sh\n: > "$GIT_INDEX_FILE.lock"\nprintf "%s" "$$" > "$PID_FILE"\nexec /bin/sleep 30\n')
    fake_git.chmod(0o700)
    pid_file = tmp_path / "child.pid"
    with monkeypatch.context() as patch:
        patch.setattr(cm, "resolve_usable_git", lambda env: str(fake_git))
        result = cm._run_git(["add", "-A"], store, str(project), timeout=2,
                             index_file=index, extra_env={"PID_FILE": str(pid_file)})
    assert not result[0]
    assert "timed out" in result[2]
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
    assert not lock_for(index).exists()
    assert cm.CheckpointManager(enabled=True).ensure_checkpoint(str(project), "retry")


@pytest.mark.parametrize("kind", ["symlink", "directory"])
def test_nonregular_lock_is_never_removed(project, monkeypatch, kind):
    no_holders(monkeypatch)
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    index.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_for(index)
    if kind == "symlink":
        target = project / "valuable.txt"
        target.write_text("untouched")
        lock.symlink_to(target)
    else:
        lock.mkdir()
    old = time.time() - 4 * cm._GIT_TIMEOUT - 1
    os.utime(lock, (old, old), follow_symlinks=False)
    cm._cleanup_index_lock(lock)
    assert lock.lstat()
    if kind == "symlink":
        assert target.read_text() == "untouched"


def test_cleanup_unlink_failure_is_nonfatal(project, monkeypatch):
    no_holders(monkeypatch)
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    lock = make_lock(index, age=4 * cm._GIT_TIMEOUT + 1)
    real_unlink = Path.unlink

    def unlink(path, *args, **kwargs):
        if path == lock:
            raise PermissionError("fixture")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    cm._cleanup_index_lock(lock)
    assert lock.exists()


def test_real_lsof_respects_open_stale_lock(project):
    if shutil.which("lsof") is None:
        pytest.skip("lsof is unavailable")
    index = cm._index_path(cm._store_path(), cm._project_hash(str(project)))
    lock = make_lock(index, age=4 * cm._GIT_TIMEOUT + 1)
    with lock.open("rb"):
        assert not cm.CheckpointManager(enabled=True).ensure_checkpoint(str(project), "busy")
        assert lock.exists()
    assert cm.CheckpointManager(enabled=True).ensure_checkpoint(str(project), "released")
    assert not lock.exists()
