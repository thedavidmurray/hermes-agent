"""Foreground terminal execute must return when the inner wait loop wedges.

#94285: a hung ``_wait_for_process`` (Windows pipe/poll, blocked loop thread)
silently disabled every asyncio timer in the process. ``execute()`` now
bounds spawn+wait with ``run_bounded_sync`` so the wall-clock deadline
survives a wedged wait, and ``on_timeout`` kills the process tree.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from terminal_backends.local import LocalEnvironment
import terminal_backends.environment as base_mod


def test_execute_returns_when_wait_loop_never_returns(monkeypatch):
    """A wedged inner wait cannot hold execute() past timeout + grace."""
    monkeypatch.setattr(LocalEnvironment, "_wait_cleanup_grace_s", 0.05)

    env = LocalEnvironment()
    fake_proc = SimpleNamespace(pid=424242)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: fake_proc)

    def _hang(*_a, **_k):
        time.sleep(30)
        return {"output": "late", "returncode": 0}

    monkeypatch.setattr(env, "_wait_for_process", _hang)
    killed: list = []
    monkeypatch.setattr(env, "_kill_process", lambda proc: killed.append(("kill", proc)))
    monkeypatch.setattr(
        "agent.deadline.kill_process_tree",
        lambda pid, **_k: killed.append(("tree", pid)),
    )
    monkeypatch.setattr(env, "_update_cwd", lambda _result, **_k: None)

    start = time.monotonic()
    result = env.execute("sleep 30", timeout=1)
    elapsed = time.monotonic() - start

    assert elapsed < 4.0, f"execute hung {elapsed:.1f}s past the 1s bound"
    assert result["returncode"] == 124
    assert "timed out" in result["output"].lower()
    assert ("kill", fake_proc) in killed
    assert ("tree", 424242) in killed


def test_local_cleanup_budget_exceeds_remote_default():
    assert base_mod.BaseEnvironment._wait_cleanup_grace_s == 2.0
    assert LocalEnvironment._wait_cleanup_grace_s >= 5.2


def test_bounded_local_cleanup_is_not_abandoned(monkeypatch, caplog):
    """Local's legal kill/reap/drain budget must finish before the outer backstop."""
    monkeypatch.setattr(LocalEnvironment, "init_session", lambda self: None)
    env = LocalEnvironment()
    proc = SimpleNamespace(pid=None, poll=lambda: None)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: proc)
    monkeypatch.setattr(env, "_update_cwd", lambda _result, **_k: None)
    cleanup_done = threading.Event()
    pause = threading.Event()
    kills = []

    class Drain:
        def join(self, timeout):
            pause.wait(timeout)
            cleanup_done.set()

    def start_drain(_proc, output, _stop):
        output.append("partial output before deadline\n")
        return Drain()

    def kill(_proc):
        kills.append(_proc)
        pause.wait(3.2)

    monkeypatch.setattr(base_mod, "_start_drain_thread", start_drain)
    monkeypatch.setattr(env, "_kill_process", kill)
    try:
        result = env.execute("pending command", timeout=1)
        completed_at_return = cleanup_done.is_set()
    finally:
        assert cleanup_done.wait(10)

    assert completed_at_return
    assert kills == [proc]
    assert result["returncode"] == 124
    assert result["hermes_timed_out"] is True
    assert "partial output before deadline" in result["output"]
    assert not any("worker abandoned" in record.message for record in caplog.records)


def test_execute_parent_interrupt_still_kills_wait_on_deadline_worker(monkeypatch):
    """/stop targets the tool-worker tid; the deadline worker must honor it."""
    from tools.context import set_interrupt, is_interrupted

    env = LocalEnvironment()
    fake_proc = SimpleNamespace(pid=None, poll=lambda: None, stdout=None)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: fake_proc)

    seen = {"parent": False}

    def _wait(_proc, timeout=120, *, bounded_capture=False, watch_interrupt_tid=None, output=None):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            from tools.context import is_thread_interrupted

            if is_interrupted() or is_thread_interrupted(watch_interrupt_tid):
                seen["parent"] = True
                return {"output": "[Command interrupted]", "returncode": 130}
            time.sleep(0.02)
        return {"output": "missed interrupt", "returncode": 0}

    monkeypatch.setattr(env, "_wait_for_process", _wait)
    monkeypatch.setattr(env, "_kill_process", lambda _proc: None)
    monkeypatch.setattr(env, "_update_cwd", lambda _result, **_k: None)

    parent_tid = __import__("threading").get_ident()

    def _interrupt_soon():
        time.sleep(0.05)
        set_interrupt(True, thread_id=parent_tid)

    import threading

    interrupter = threading.Thread(target=_interrupt_soon, daemon=True)
    interrupter.start()
    try:
        result = env.execute("sleep 30", timeout=5)
    finally:
        interrupter.join(timeout=5)
        set_interrupt(False, thread_id=parent_tid)

    assert seen["parent"] is True
    assert result["returncode"] == 130


def test_execute_worker_sees_caller_activity_callback(monkeypatch):
    """Heartbeats must fire on the deadline worker, not only the tool thread."""
    env = LocalEnvironment()
    fake_proc = SimpleNamespace(pid=None)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: fake_proc)
    seen = {"cb": "unset"}

    def _wait(*_a, **_k):
        seen["cb"] = base_mod.get_activity_callback()
        return {"output": "ok", "returncode": 0}

    monkeypatch.setattr(env, "_wait_for_process", _wait)
    monkeypatch.setattr(env, "_update_cwd", lambda _r, **_k: None)

    def _cb(_msg):
        pass

    base_mod.set_activity_callback(_cb)
    try:
        result = env.execute("echo ok", timeout=5)
    finally:
        base_mod.set_activity_callback(None)

    assert result["returncode"] == 0
    assert seen["cb"] is _cb
