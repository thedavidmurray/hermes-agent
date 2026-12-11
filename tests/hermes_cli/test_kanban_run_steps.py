"""Durable run steps and supervised resume (Pi Durable Gap 2, ``docs/design/run-steps-resume.md``).

Behaviour tests against a real board, a real ``state.db`` and the real agent loop (provider mocked):
a worker run checkpoints its steps, a crash goes through the dispatcher's real crash sweep, the
next claim resumes it, and the resumed run is seeded from the recorded history. Also covers the
flag-off contract (nothing changes), escalation, the breaker, and the resume guard.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# Imported at collection, before the home-I/O tripwire arms: the agent loop's bootstrap probes the
# checkout's git dir, which lives under the real ~/.hermes for worktree lanes.
import agent.conversation_loop
import run_agent
from hermes_state import SessionDB

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_run_steps as steps
from persistence.core.errors import AuthorityRefusal


class Crash(BaseException):
    """A worker death: not an ``Exception``, so no turn handler converts it into a result."""


@pytest.fixture(autouse=True)
def _no_titles(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for pin in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
                "HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB", steps.CHECKPOINT_ENV):
        monkeypatch.delenv(pin, raising=False)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setattr(steps, "durable_steps_enabled", lambda: True)


@pytest.fixture
def state_db(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    yield db
    db.close()


def _host():
    return kb._claimer_id().split(":", 1)[0]


def _board_path() -> str:
    return str(kb.kanban_db_path(board="default").resolve())


def _claim(conn, tid, tag):
    task = kb.claim_task(conn, tid, claimer=f"{_host()}:{tag}")
    assert task is not None
    run = conn.execute("SELECT * FROM task_runs WHERE id = ?", (task.current_run_id,)).fetchone()
    return task, run


def _crash(conn, tid):
    """The dispatcher's real dead-worker sweep books this run's crash."""
    dead = subprocess.Popen(["true"])
    dead.wait()
    kbd._set_worker_pid(conn, tid, dead.pid)
    task = kb.get_task(conn, tid)
    with kb.write_txn(conn):  # the owner-side interpreter bound to this run died with it
        kb._append_event(conn, tid, "worker_bound", {"pid": dead.pid, "claim_lock": task.claim_lock,
                                                     "started_at": None}, run_id=task.current_run_id)
    conn.execute("UPDATE tasks SET started_at = started_at - 9999 WHERE id=?", (tid,))
    conn.execute("UPDATE task_runs SET started_at = started_at - 9999 WHERE task_id=?", (tid,))
    conn.commit()
    kbd._record_worker_exit(dead.pid, 1 << 8)
    assert tid in kbd.detect_crashed_workers(conn)


def _admit(conn, tid, run_id, state_path, session_id):
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "owner_admitted",
                         {"db": str(Path(state_path).resolve()), "session_id": session_id}, run_id=run_id)


def _bind_env(monkeypatch, task, run_id, lock):
    monkeypatch.setenv(steps.CHECKPOINT_ENV, "1")
    monkeypatch.setenv("HERMES_KANBAN_DB", _board_path())
    monkeypatch.setenv("HERMES_KANBAN_TASK", task)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", lock)
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")


def _steps_of(conn, run_id):
    return conn.execute("SELECT * FROM run_steps WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall()


# ── the real agent loop ──────────────────────────────────────────────────


def _agent(state: SessionDB, session_id: str):
    home = Path(tempfile.mkdtemp(prefix="hermes-test-home-"))
    (home / "logs").mkdir(parents=True, exist_ok=True)
    defs = [{"type": "function", "function": {"name": "stub_write", "description": "side effect",
                                              "parameters": {"type": "object", "properties": {}}}}]
    with (patch("tools.schemas.get_tool_definitions", return_value=defs),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI"),
          patch("run_agent._hermes_home", home),
          patch("agent.model_metadata.fetch_model_metadata", return_value={})):
        agent = run_agent.AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                                  skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    if state.get_session(session_id) is None:
        state.create_session(session_id=session_id, source="kanban", model="test/model")
    agent._session_db = agent.persistence = state._store
    agent._session_db_created, agent.session_id = True, session_id
    agent._last_flushed_db_idx, agent._flushed_db_message_ids = 0, set()
    agent._flushed_db_message_session_id, agent._persist_disabled = None, False
    return agent


def _tool_response(call_id, n):
    tc = SimpleNamespace(id=call_id, type="function",
                         function=SimpleNamespace(name="stub_write", arguments=json.dumps({"n": n})))
    msg = SimpleNamespace(content="", tool_calls=[tc])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                           model="test/model", usage=None)


def _text_response(text):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                           model="test/model", usage=None)


def _run(agent, responses, tool, prompt="work kanban task", history=None):
    agent.client.chat.completions.create.side_effect = responses
    with (patch("tools.calls.handle_function_call", side_effect=tool),
          patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
          patch.object(agent, "_cleanup_task_resources")):
        return agent.run_conversation(prompt, conversation_history=history)


class Counter:
    """The stub tool: counts real executions; ``crash_on`` dies inside the Nth execution."""

    def __init__(self, crash_on=None):
        self.calls, self.crash_on = [], crash_on

    def __call__(self, name, args, *a, **k):
        self.calls.append(args)
        if self.crash_on is not None and len(self.calls) == self.crash_on:
            raise Crash("worker killed inside the tool")
        return json.dumps({"ok": True, "n": args.get("n")})


def _die_at_llm_call(monkeypatch, n):
    """The worker dies while issuing its Nth model call (after its ``llm_turn`` step is recorded).
    Raised on the loop thread: a provider mock raising there would die in the request thread."""
    real = steps.StepRecorder.begin_llm
    count = {"n": 0}

    def begin_llm(self, *a, **k):
        seq = real(self, *a, **k)
        count["n"] += 1
        if count["n"] == n:
            raise Crash("worker killed during the model call")
        return seq
    monkeypatch.setattr(steps.StepRecorder, "begin_llm", begin_llm)
    return lambda: monkeypatch.setattr(steps.StepRecorder, "begin_llm", real)


def _crashed_first_run(conn, state, monkeypatch, tmp_path, *, tool, responses):
    """Run 1 of a fresh card under checkpointing until it dies, then the crash sweep runs."""
    restore = None
    if responses and isinstance(responses[-1], Crash):
        restore = _die_at_llm_call(monkeypatch, len(responses))
        responses = responses[:-1]
    tid = kb.create_task(conn, title="durable", assignee="w")
    task, run = _claim(conn, tid, "A")
    assert run["checkpointing"] == 1 and run["resume_of_run_id"] is None
    _admit(conn, tid, run["id"], tmp_path / "state.db", "s-run1")
    _bind_env(monkeypatch, tid, run["id"], task.claim_lock)
    agent = _agent(state, "s-run1")
    with pytest.raises(Crash):
        _run(agent, responses, tool)
    if restore is not None:
        restore()
    _crash(conn, tid)
    return tid, run["id"]


def _resume_claim(conn, tid, tmp_path, monkeypatch, session_id="s-run2"):
    """The next claim + the gateway's resume seed for its new session (``session_kanban``)."""
    from gateway.session_kanban import _seed_resume
    task, run = _claim(conn, tid, "B")
    state = SessionDB(db_path=tmp_path / "state.db")
    state.create_session(session_id=session_id, source="kanban", model="test/model")
    context = {"db": _board_path(), "resume_of_run_id": run["resume_of_run_id"]}
    params = {"task_id": tid, "run_id": run["id"]}
    authority = SimpleNamespace(db=state)
    seeded = None
    if run["resume_of_run_id"] is not None:
        try:
            _seed_resume(authority, SimpleNamespace(session_id=session_id), params, context,
                         str((tmp_path / "state.db").resolve()))
            seeded = True
        except AuthorityRefusal as exc:
            seeded = exc
    return task, run, state, seeded


# ── acceptance: crash after N steps, resume, finish ──────────────────────


def test_crash_after_n_steps_resumes_without_rerunning_tools(conn, flag_on, state_db, tmp_path, monkeypatch):
    tool = Counter()
    tid, run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=tool, responses=[
        _tool_response("c1", 1), _tool_response("c2", 2), Crash("provider call killed the worker")])
    assert len(tool.calls) == 2

    # Steps were written in order, started → completed, each pointing at a real state.db row.
    rows = _steps_of(conn, run1)
    assert [(r["kind"], r["status"]) for r in rows] == [
        ("llm_turn", "completed"), ("tool_call", "completed"),
        ("llm_turn", "completed"), ("tool_call", "completed"), ("llm_turn", "started")]
    assert [r["seq"] for r in rows] == [1, 2, 3, 4, 5]
    uids = {m["message_uid"] for m in steps._resolve_holder(state_db)._read_all("SELECT message_uid FROM messages WHERE session_id='s-run1'")}
    for r in rows[:4]:
        assert r["output_ref"].startswith("state:s-run1/") and r["output_ref"].rsplit("/", 1)[1] in uids
    assert {r["replay_class"] for r in rows if r["kind"] == "tool_call"} == {"unsafe"}

    task = kb.get_task(conn, tid)
    assert task.status == "ready" and task.consecutive_failures == 1

    task, run2, state2, seeded = _resume_claim(conn, tid, tmp_path, monkeypatch)
    assert seeded is True
    assert run2["resume_of_run_id"] == run1 and run2["checkpointing"] == 1
    claimed = conn.execute("SELECT payload FROM task_events WHERE run_id=? AND kind='claimed'", (run2["id"],)).fetchone()
    assert json.loads(claimed[0])["resume_of"] == run1

    history = state2.get_messages_as_conversation("s-run2")
    assert [m.get("tool_call_id") for m in history if m["role"] == "tool"] == ["c1", "c2"]
    marker = steps.resume_seed_marker(state2, "s-run2")
    assert marker["source_run_id"] == run1 and marker["last_completed_seq"] == 4

    # The resumed run continues from the first incomplete step: only the model call is re-issued.
    _bind_env(monkeypatch, tid, run2["id"], task.claim_lock)
    agent = _agent(state2, "s-run2")
    # (The worker never calls kanban_complete here, so the stop gate nudges once more.)
    result = _run(agent, [_text_response("done")] * 4, tool, prompt=steps.resume_note(marker), history=history)
    assert result["final_response"] == "done"
    assert len(tool.calls) == 2, "a completed (unsafe) tool step was re-executed on resume"
    run2_steps = _steps_of(conn, run2["id"])
    # Only model calls ran; the final one is completed (a stop-gate-nudged reply may stay ``started``,
    # which resume ignores: an LLM turn has no external effect).
    assert {r["kind"] for r in run2_steps} == {"llm_turn"} and run2_steps[-1]["status"] == "completed"

    assert kb.complete_task(conn, tid, result="done", expected_run_id=run2["id"])
    task = kb.get_task(conn, tid)
    assert task.status == "done" and task.consecutive_failures == 0
    state2.close()


def test_resume_seed_is_idempotent(conn, flag_on, state_db, tmp_path, monkeypatch):
    tool = Counter()
    tid, run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=tool, responses=[
        _tool_response("c1", 1), Crash("killed")])
    _, _run2, state2, seeded = _resume_claim(conn, tid, tmp_path, monkeypatch)
    assert seeded is True
    before = len(state2.get_messages_as_conversation("s-run2"))
    plan = steps.resume_plan(conn, state2, run1, owner_db_path=str(tmp_path / "state.db"))
    assert steps.seed_resume_session(state2, "s-run2", plan) is False
    assert len(state2.get_messages_as_conversation("s-run2")) == before
    state2.close()


# ── acceptance: unsafe tools are never re-run; incomplete unsafe escalates ──


def test_unsafe_started_escalates_and_unblock_starts_fresh(conn, flag_on, state_db, tmp_path, monkeypatch):
    tool = Counter(crash_on=2)
    tid, run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=tool, responses=[
        _tool_response("c1", 1), _tool_response("c2", 2)])
    assert [(r["step_key"], r["status"]) for r in _steps_of(conn, run1) if r["kind"] == "tool_call"] == [
        ("tool:c1", "completed"), ("tool:c2", "started")]

    _, _run2, state2, seeded = _resume_claim(conn, tid, tmp_path, monkeypatch)
    assert isinstance(seeded, AuthorityRefusal) and str(seeded) == "kanban_resume_escalated"
    task = kb.get_task(conn, tid)
    assert task.status == "blocked" and task.block_kind == "needs_input"
    ev = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind='resume_escalated'", (tid,)).fetchone()
    payload = json.loads(ev[0])
    assert payload["source_run_id"] == run1 and payload["tool_name"] == "stub_write" and payload["seq"] == 4
    assert state2.get_messages_as_conversation("s-run2") == []  # never seeded
    assert len(tool.calls) == 2  # the crashing call ran once, and never again

    # v1: an operator unblock means "start a fresh run".
    assert kb.unblock_task(conn, tid)
    _, run3 = _claim(conn, tid, "C")
    assert run3["resume_of_run_id"] is None
    state2.close()


def test_safe_started_gets_synthetic_result(conn, flag_on, state_db, tmp_path, monkeypatch):
    policy = tmp_path / "replay.yaml"
    policy.write_text(json.dumps({"tools": {"stub_write": "safe"}, "default": "unsafe"}))
    monkeypatch.setattr(steps, "replay_policy_path", lambda: policy)
    tool = Counter(crash_on=2)
    tid, run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=tool, responses=[
        _tool_response("c1", 1), _tool_response("c2", 2)])
    assert {r["replay_class"] for r in _steps_of(conn, run1) if r["kind"] == "tool_call"} == {"safe"}

    _, _run2, state2, seeded = _resume_claim(conn, tid, tmp_path, monkeypatch)
    assert seeded is True
    rows = steps._resolve_holder(state2)._read_all("SELECT tool_call_id, effect_disposition, content FROM messages "
                            "WHERE session_id='s-run2' AND role='tool' ORDER BY id")
    assert [(r["tool_call_id"], r["effect_disposition"]) for r in rows][-1] == ("c2", "none")
    assert "did not complete" in rows[-1]["content"]
    assert steps.resume_seed_marker(state2, "s-run2")["closed_calls"] == ["stub_write"]
    state2.close()


def test_started_with_flushed_row_reconciles(conn, flag_on, state_db, tmp_path, monkeypatch):
    real_complete = steps.StepRecorder.complete

    def complete(self, step_key, output_ref):
        if step_key == "tool:c2":
            raise Crash("killed between the state.db flush and the board write")
        return real_complete(self, step_key, output_ref)
    monkeypatch.setattr(steps.StepRecorder, "complete", complete)
    tool = Counter()
    tid, _run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=tool, responses=[
        _tool_response("c1", 1), _tool_response("c2", 2)])
    monkeypatch.setattr(steps.StepRecorder, "complete", real_complete)

    _, _run2, state2, seeded = _resume_claim(conn, tid, tmp_path, monkeypatch)
    assert seeded is True
    marker = steps.resume_seed_marker(state2, "s-run2")
    assert marker["reconciled_seqs"] == [4] and marker["closed_calls"] == []
    assert [m.get("tool_call_id") for m in state2.get_messages_as_conversation("s-run2") if m["role"] == "tool"] == ["c1", "c2"]
    assert len(tool.calls) == 2
    state2.close()


@pytest.mark.parametrize("tamper", ["input_hash", "output_ref"])
def test_divergence_escalates(conn, flag_on, state_db, tmp_path, monkeypatch, tamper):
    tool = Counter()
    tid, run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=tool, responses=[
        _tool_response("c1", 1), Crash("killed")])
    value = "0" * 64 if tamper == "input_hash" else "state:s-run1/not-a-row"
    conn.execute(f"UPDATE run_steps SET {tamper} = ? WHERE run_id = ? AND step_key = 'tool:c1'", (value, run1))
    conn.commit()
    _, _, state2, seeded = _resume_claim(conn, tid, tmp_path, monkeypatch)
    assert isinstance(seeded, AuthorityRefusal)
    ev = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind='resume_escalated'", (tid,)).fetchone()
    assert json.loads(ev[0])["cause"].startswith(f"resume_diverged: run {run1} step 2 stub_write")
    assert kb.get_task(conn, tid).status == "blocked"
    state2.close()


def test_resume_source_in_another_store_escalates(conn, flag_on, state_db, tmp_path, monkeypatch):
    _tid, run1 = _crashed_first_run(conn, state_db, monkeypatch, tmp_path, tool=Counter(), responses=[
        _tool_response("c1", 1), Crash("killed")])
    with pytest.raises(steps.ResumeEscalation, match="resume_source_unavailable"):
        steps.resume_plan(conn, state_db, run1, owner_db_path=str(tmp_path / "other-state.db"))


# ── the recorder's lease ─────────────────────────────────────────────────


def test_begin_refuses_without_live_claim(conn, flag_on, monkeypatch):
    tid = kb.create_task(conn, title="lease", assignee="w")
    task, run = _claim(conn, tid, "A")
    rec = steps.StepRecorder(db_path=_board_path(), task_id=tid, run_id=run["id"], claim_lock=task.claim_lock)
    rec.begin("tool:x", "tool_call", "h", tool_name="stub_write")
    _crash(conn, tid)
    with pytest.raises(steps.StepLeaseLost):
        rec.begin("tool:y", "tool_call", "h", tool_name="stub_write")


def test_lost_lease_never_runs_the_tool(conn, flag_on, state_db, tmp_path, monkeypatch):
    tid = kb.create_task(conn, title="lease", assignee="w")
    _task, run = _claim(conn, tid, "A")
    _bind_env(monkeypatch, tid, run["id"], "someone-else")  # not this run's claim
    tool = Counter()
    result = _run(_agent(state_db, "s-x"), [_tool_response("c1", 1), _text_response("x")], tool)
    assert tool.calls == []
    assert result["turn_exit_reason"] == "session_persistence_failed"
    assert _steps_of(conn, run["id"]) == []


def test_replay_class_precedence(tmp_path, monkeypatch):
    policy = tmp_path / "replay.yaml"
    monkeypatch.setattr(steps, "replay_policy_path", lambda: policy)
    assert steps.replay_class_for("tool_call", "terminal") == "unsafe"  # no file: every tool unsafe
    assert steps.replay_class_for("llm_turn") == "safe" and steps.replay_class_for("artifact") == "safe"
    monkeypatch.setattr(steps, "_registry_replay_field", lambda name: "unsafe" if name == "both" else
                        ("safe" if name == "reg" else None))
    policy.write_text(json.dumps({"tools": {"both": "safe", "bad": "maybe"}, "default": "safe"}))
    assert steps.replay_class_for("tool_call", "both") == "safe"   # file entry beats registry
    assert steps.replay_class_for("tool_call", "reg") == "safe"    # registry field
    assert steps.replay_class_for("tool_call", "other") == "safe"  # file default
    policy.write_text("{not yaml: [")
    assert steps.replay_class_for("tool_call", "other") == "unsafe"


# ── acceptance: the breaker counts resume attempts ───────────────────────


def _record_step(conn, tid, run):
    steps.StepRecorder(db_path=_board_path(), task_id=tid, run_id=run["id"],
                       claim_lock=run["claim_lock"]).begin("llm:1", "llm_turn", "h")


def test_breaker_trips_on_resume_loop(conn, flag_on):
    tid = kb.create_task(conn, title="loop", assignee="w")
    _, run1 = _claim(conn, tid, "A")
    _record_step(conn, tid, run1)
    _crash(conn, tid)
    assert kb.get_task(conn, tid).consecutive_failures == 1
    _, run2 = _claim(conn, tid, "B")
    assert run2["resume_of_run_id"] == run1["id"]
    _record_step(conn, tid, run2)
    _crash(conn, tid)
    task = kb.get_task(conn, tid)
    assert task.status == "blocked" and task.consecutive_failures == kbd.DEFAULT_FAILURE_LIMIT
    assert conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND kind='gave_up'", (tid,)).fetchone()


def test_max_retries_allows_two_resumes(conn, flag_on):
    tid = kb.create_task(conn, title="loop", assignee="w", max_retries=3)
    prev = None
    for attempt in "ABC":
        task, run = _claim(conn, tid, attempt)
        assert run["resume_of_run_id"] == (prev["id"] if prev else None)
        _record_step(conn, tid, run)
        _crash(conn, tid)
        prev = run
    task = kb.get_task(conn, tid)
    assert task.status == "blocked" and task.consecutive_failures == 3



def test_resume_that_died_before_its_first_step_resumes_the_original_source(conn, flag_on):
    """Run 1 does work and crashes; run 2 (its resume) dies before recording a step. Run 3 must
    still resume run 1, never start fresh and re-execute run 1's completed steps."""
    tid = kb.create_task(conn, title="chain", assignee="w", max_retries=3)
    _, run1 = _claim(conn, tid, "A")
    _record_step(conn, tid, run1)
    _crash(conn, tid)
    _, run2 = _claim(conn, tid, "B")
    assert run2["resume_of_run_id"] == run1["id"]
    _crash(conn, tid)
    _, run3 = _claim(conn, tid, "C")
    assert run3["resume_of_run_id"] == run1["id"]


def test_fresh_run_without_steps_is_not_resumed(conn, flag_on):
    """A first run that crashed before any step has nothing to protect: the next run is fresh."""
    tid = kb.create_task(conn, title="nothing yet", assignee="w", max_retries=3)
    _claim(conn, tid, "A")
    _crash(conn, tid)
    _, run2 = _claim(conn, tid, "B")
    assert run2["resume_of_run_id"] is None

# ── flag off: identical to today ─────────────────────────────────────────


def test_flag_off_unchanged(conn, state_db, tmp_path, monkeypatch):
    assert steps.durable_steps_enabled() is False  # default
    tid = kb.create_task(conn, title="plain", assignee="w")
    task, run1 = _claim(conn, tid, "A")
    assert run1["checkpointing"] == 0 and run1["resume_of_run_id"] is None
    # A worker without the checkpoint pin records nothing, even with every other pin present.
    for k, v in (("HERMES_KANBAN_DB", _board_path()), ("HERMES_KANBAN_TASK", tid),
                 ("HERMES_KANBAN_RUN_ID", str(run1["id"])), ("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock)):
        monkeypatch.setenv(k, v)
    assert steps.StepRecorder.from_env() is None
    tool = Counter()
    _run(_agent(state_db, "s-off"), [_tool_response("c1", 1), _text_response("done")], tool)
    assert len(tool.calls) == 1
    _crash(conn, tid)
    _, run2 = _claim(conn, tid, "B")
    assert run2["resume_of_run_id"] is None and run2["checkpointing"] == 0
    assert conn.execute("SELECT COUNT(*) FROM run_steps").fetchone()[0] == 0
    claimed = conn.execute("SELECT payload FROM task_events WHERE run_id=? AND kind='claimed'", (run2["id"],)).fetchone()
    assert "resume_of" not in json.loads(claimed[0])


# ── migration ────────────────────────────────────────────────────────────


def test_migration_adds_table_and_columns_idempotently(kanban_home):
    path = kanban_home / "legacy.db"
    seed = sqlite3.connect(path)
    seed.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL,"
                 " status TEXT NOT NULL, created_at INTEGER NOT NULL)")
    seed.execute("CREATE TABLE task_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,"
                 " profile TEXT, step_key TEXT, status TEXT NOT NULL, claim_lock TEXT, claim_expires INTEGER,"
                 " worker_pid INTEGER, max_runtime_seconds INTEGER, last_heartbeat_at INTEGER,"
                 " started_at INTEGER NOT NULL, ended_at INTEGER, outcome TEXT, summary TEXT,"
                 " metadata TEXT, error TEXT)")
    seed.execute("INSERT INTO task_runs (task_id, status, started_at) VALUES ('t_old', 'done', 1)")
    seed.commit()
    seed.close()
    for _ in range(2):  # the second connect is a no-op
        c = kbc.connect(path)
        try:
            cols = {r["name"]: r for r in c.execute("PRAGMA table_info(task_runs)")}
            assert cols["checkpointing"]["dflt_value"] == "0" and "resume_of_run_id" in cols
            assert tuple(c.execute("SELECT checkpointing, resume_of_run_id FROM task_runs").fetchone()) == (0, None)
            assert {r["name"] for r in c.execute("PRAGMA table_info(run_steps)")} >= {
                "run_id", "task_id", "seq", "step_key", "kind", "input_hash", "output_ref", "replay_class",
                "status", "claim_lock"}
            assert c.execute("SELECT 1 FROM sqlite_master WHERE name='idx_run_steps_task'").fetchone()
        finally:
            c.close()


def test_fresh_and_rebuilt_task_runs_match():
    fresh = sqlite3.connect(":memory:")
    fresh.executescript(kb.SCHEMA_SQL)
    rebuilt = sqlite3.connect(":memory:")
    rebuilt.execute(kbc._REBUILD_SPECS["task_runs"][0])
    shape = lambda c: [(r[1], r[2], r[3], r[4]) for r in c.execute("PRAGMA table_info(task_runs)")]
    assert shape(fresh) == shape(rebuilt)
    assert [n for n, _ in kbc._TASK_RUN_COLUMNS][-2:] == ["checkpointing", "resume_of_run_id"]


def test_delete_task_removes_run_steps(conn, flag_on):
    tid = kb.create_task(conn, title="gone", assignee="w")
    _, run = _claim(conn, tid, "A")
    _record_step(conn, tid, run)
    assert kb.delete_task(conn, tid)
    assert conn.execute("SELECT COUNT(*) FROM run_steps WHERE task_id=?", (tid,)).fetchone()[0] == 0


def test_attachment_under_bound_run_is_an_artifact_step(conn, flag_on, tmp_path, monkeypatch):
    tid = kb.create_task(conn, title="art", assignee="w")
    task, run = _claim(conn, tid, "A")
    _bind_env(monkeypatch, tid, run["id"], task.claim_lock)
    blob = tmp_path / "out.txt"
    blob.write_text("artifact")
    att = kb.add_attachment(conn, tid, filename="out.txt", stored_path=str(blob))
    (row,) = _steps_of(conn, run["id"])
    assert (row["kind"], row["status"], row["replay_class"]) == ("artifact", "completed", "safe")
    assert row["output_ref"] == f"attachment:{att}#sha256={steps.blob_sha256(str(blob))}"


# ── resume guard (spec §4) ───────────────────────────────────────────────


def _guard_setup(conn, state_db, tmp_path):
    tid = kb.create_task(conn, title="guard", assignee="w")
    task, run = _claim(conn, tid, "A")
    for sid in ("worker-own", "worker-other"):
        state_db.create_session(sid, "kanban")
        state_db.append_message(sid, "user", "hello")
    _admit(conn, tid, run["id"], tmp_path / "state.db", "worker-own")
    pins = {"HERMES_KANBAN_TASK": tid, "HERMES_KANBAN_RUN_ID": str(run["id"]),
            "HERMES_KANBAN_CLAIM_LOCK": task.claim_lock, "HERMES_KANBAN_BOARD": "default",
            "HERMES_KANBAN_DB": _board_path()}
    return tid, run, pins


def _refusal(state_db, sid):
    from hermes_cli.kanban_resume_guard import kanban_resume_refusal
    return kanban_resume_refusal(state_db, sid)


@pytest.mark.parametrize("durable", [False, True])
def test_guard_refuses_resume_without_ownership_env(conn, state_db, tmp_path, monkeypatch, durable):
    monkeypatch.setattr(steps, "durable_steps_enabled", lambda: durable)
    _guard_setup(conn, state_db, tmp_path)
    assert _refusal(state_db, "worker-own") is not None


def test_guard_refuses_unsupervised_resume(conn, flag_on, state_db, tmp_path, monkeypatch):
    tid, run, pins = _guard_setup(conn, state_db, tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)  # the legacy grant alone is not enough
    assert _refusal(state_db, "worker-own") is not None
    for k, v in pins.items():
        monkeypatch.setenv(k, v)
    assert _refusal(state_db, "worker-other") is not None  # another run's session
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "stale-lock")
    assert _refusal(state_db, "worker-own") is not None
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", pins["HERMES_KANBAN_CLAIM_LOCK"])
    monkeypatch.delenv("HERMES_KANBAN_BOARD")
    assert _refusal(state_db, "worker-own") is not None  # every pin required
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
    conn.execute("UPDATE task_runs SET claim_expires = 1 WHERE id = ?", (run["id"],))
    conn.commit()
    assert _refusal(state_db, "worker-own") is not None  # expired lease


def test_guard_allows_live_matching_claim(conn, flag_on, state_db, tmp_path, monkeypatch):
    tid, run, pins = _guard_setup(conn, state_db, tmp_path)
    for k, v in pins.items():
        monkeypatch.setenv(k, v)
    assert _refusal(state_db, "worker-own") is None
    # A resume run's process may also open its resume source's session.
    _crash(conn, tid)
    conn.execute("INSERT INTO run_steps (run_id, task_id, seq, step_key, kind, input_hash, replay_class, "
                 "status, claim_lock, created_at) VALUES (?, ?, 1, 'llm:1', 'llm_turn', 'h', 'safe', "
                 "'started', ?, 1)", (run["id"], tid, pins["HERMES_KANBAN_CLAIM_LOCK"]))
    conn.commit()
    task2, run2 = _claim(conn, tid, "B")
    assert run2["resume_of_run_id"] == run["id"]
    state_db.create_session("worker-resume", "kanban")
    _admit(conn, tid, run2["id"], tmp_path / "state.db", "worker-resume")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run2["id"]))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task2.claim_lock)
    assert _refusal(state_db, "worker-resume") is None
    assert _refusal(state_db, "worker-own") is None
    assert _refusal(state_db, "worker-other") is not None


def test_guard_flag_off_keeps_legacy_exemption(conn, state_db, tmp_path, monkeypatch):
    """Flag off: ``HERMES_KANBAN_TASK`` alone still exempts, exactly as before."""
    tid, _, _ = _guard_setup(conn, state_db, tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    assert _refusal(state_db, "worker-other") is None
