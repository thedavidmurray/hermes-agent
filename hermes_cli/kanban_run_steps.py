"""Run step checkpoints and supervised resume (Pi Durable Gap 2).

Contract: ``docs/design/run-steps-resume.md``. Everything here is inert unless the dispatcher
stamped ``task_runs.checkpointing = 1`` at claim, which it only does while ``kanban.durable_steps``
is on (default off):

- :class:`StepRecorder` writes ``run_steps`` rows (``started`` before an effect, ``completed``
  once its output is durable in the owner's ``state.db``) under the live claim, never without it.
- :func:`resume_plan` proves a crashed run's history from those rows and its transcript, and
  :func:`seed_resume_session` copies that history into the resume run's new session.
- :func:`escalate_resume` blocks the card (``needs_input``) when history cannot be proven or an
  unsafe step was left incomplete with no recorded output.

kanban.db never stores outputs: ``output_ref`` points at a ``state.db`` row
(``state:<session_id>/<message_uid>``) or an attachment blob
(``attachment:<id>#sha256=<hex>``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Config key under ``kanban:`` in config.yaml. Default off: the dispatcher never stamps
# ``checkpointing`` and nothing in this module writes.
DURABLE_STEPS_CONFIG_KEY = "durable_steps"
# Gap 1 replay-policy file (``{tools: {<name>: safe|unsafe}, default: unsafe}``). The path is not
# final yet: this constant (relative to HERMES_HOME) is the one default, ``kanban.replay_policy_path``
# overrides it, and an absent file means every tool is ``unsafe``.
REPLAY_POLICY_CONFIG_KEY = "replay_policy_path"
DEFAULT_REPLAY_POLICY_PATH = "kanban/replay_policy.yaml"

CHECKPOINT_ENV = "HERMES_KANBAN_CHECKPOINT"
RESUME_SEED_META_PREFIX = "kanban_resume_seed:"
RESUME_NOT_COMPLETED_TEXT = (
    "[Resume: this call did not complete before the worker stopped and has no recorded effect. "
    "Re-issue it if still needed.]"
)
RESUMABLE_OUTCOMES = ("crashed", "timed_out", "reclaimed")

SAFE, UNSAFE = "safe", "unsafe"


class StepLeaseLost(RuntimeError):
    """The run's claim is gone: no step (and so no side effect) may start under it."""


def _kanban_config() -> dict:
    try:
        # Read-only (no deepcopy): this runs inside every claim txn; callers only .get() it.
        from hermes_cli.config import load_config_readonly
        cfg = (load_config_readonly() or {}).get("kanban") or {}
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def durable_steps_enabled() -> bool:
    """``kanban.durable_steps`` (default False), read like ``review_dispatch_enabled``."""
    return _kanban_config().get(DURABLE_STEPS_CONFIG_KEY, False) is True


# ── replay class ──────────────────────────────────────────────────────────


def replay_policy_path() -> Path:
    configured = _kanban_config().get(REPLAY_POLICY_CONFIG_KEY)
    if isinstance(configured, str) and configured.strip():
        return Path(configured).expanduser()
    from hermes_constants import get_hermes_home
    return get_hermes_home() / DEFAULT_REPLAY_POLICY_PATH


def _load_replay_policy() -> dict:
    """The Gap 1 policy file, or ``{}`` when absent/unreadable (absent = every tool unsafe)."""
    path = replay_policy_path()
    try:
        if not path.is_file():
            return {}
        import yaml  # JSON is valid YAML, so either serialisation works
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("kanban replay policy %s unreadable; treating every tool as unsafe", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def _valid_class(value: Any) -> Optional[str]:
    return value if value in (SAFE, UNSAFE) else None


def _registry_replay_field(tool_name: str) -> Optional[str]:
    try:
        from tools.registry import registry
        entry = registry.get_entry(tool_name)
    except Exception:
        return None
    return _valid_class(getattr(entry, "replay", None)) if entry is not None else None


def replay_class_for(kind: str, tool_name: Optional[str] = None) -> str:
    """``safe``/``unsafe`` for one step, resolved once at ``started`` and never reinterpreted.

    ``llm_turn`` and ``artifact`` are ``safe``. A tool: the policy file's ``tools`` entry, then the
    tool registry's ``replay`` field, then the file's ``default``, then ``unsafe``. Any missing,
    unknown or unparsable value is ``unsafe``.
    """
    if kind in ("llm_turn", "artifact"):
        return SAFE
    if kind != "tool_call" or not tool_name:
        return UNSAFE
    policy = _load_replay_policy()
    tools = policy.get("tools")
    if isinstance(tools, dict):
        found = _valid_class(tools.get(tool_name))
        if found:
            return found
    found = _registry_replay_field(tool_name)
    if found:
        return found
    return _valid_class(policy.get("default")) or UNSAFE


# ── input hashes ──────────────────────────────────────────────────────────


def _sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_tool_arguments(arguments: Any) -> str:
    """The model-emitted arguments in canonical wire form (as the assistant row persists them)."""
    # Same canonical form as ``conversation_loop._canonicalize_tool_call_arguments`` (inlined: this
    # module must stay importable without the agent loop).
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        return json.dumps(parsed, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError):
        return arguments if isinstance(arguments, str) else repr(arguments)


def tool_call_input_hash(name: str, arguments: Any) -> str:
    return _sha256({"name": name, "args": canonical_tool_arguments(arguments)})


def llm_input_hash(session_id: str, last_message_uid: Optional[str]) -> str:
    return _sha256([session_id, last_message_uid])


def blob_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_output_ref(session_id: str, message_uid: str) -> str:
    return f"state:{session_id}/{message_uid}"


def _parse_state_ref(ref: Optional[str]) -> Optional[tuple[str, str]]:
    if not ref or not ref.startswith("state:") or "/" not in ref:
        return None
    sid, uid = ref[len("state:"):].rsplit("/", 1)
    return (sid, uid) if sid and uid else None


def _assistant_tool_calls(tool_calls: Any) -> list[tuple[str, str, Any]]:
    """``[(call_id, name, arguments)]`` from an assistant row's ``tool_calls`` (JSON or list)."""
    if isinstance(tool_calls, str):
        try:
            tool_calls = json.loads(tool_calls)
        except (TypeError, ValueError):
            return []
    out = []
    for call in tool_calls or ():
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        call_id = call.get("id") or call.get("call_id")
        if call_id and isinstance(fn, dict):
            out.append((str(call_id), str(fn.get("name") or ""), fn.get("arguments", "")))
    return out


# ── recorder ──────────────────────────────────────────────────────────────


class StepRecorder:
    """Writes one run's ``run_steps`` rows. Every write is its own connection + ``write_txn``
    and re-checks the lease (``current_run_id`` and ``claim_lock``) first."""

    def __init__(self, *, db_path: str, task_id: str, run_id: int, claim_lock: str):
        self.db_path, self.task_id, self.run_id, self.claim_lock = db_path, task_id, int(run_id), claim_lock
        self._tool_calls: dict[str, tuple[str, str]] = {}  # call_id -> (name, input_hash)
        self._llm_started: set[str] = set()

    @classmethod
    def from_env(cls, env=None) -> Optional[StepRecorder]:
        """None (recording off) unless ``HERMES_KANBAN_CHECKPOINT=1`` and the DB, task, run and
        claim pins are all present."""
        env = os.environ if env is None else env
        if str(env.get(CHECKPOINT_ENV, "")).strip() != "1":
            return None
        db = str(env.get("HERMES_KANBAN_DB") or "").strip()
        task = str(env.get("HERMES_KANBAN_TASK") or "").strip()
        run = str(env.get("HERMES_KANBAN_RUN_ID") or "").strip()
        lock = str(env.get("HERMES_KANBAN_CLAIM_LOCK") or "").strip()
        if not (db and task and run.isdigit() and lock):
            return None
        return cls(db_path=db, task_id=task, run_id=int(run), claim_lock=lock)

    # Lease-checked write ------------------------------------------------

    def _lease_ok(self, conn) -> bool:
        row = conn.execute(
            "SELECT status, current_run_id, claim_lock FROM tasks WHERE id = ?", (self.task_id,),
        ).fetchone()
        return bool(row and row[0] == "running" and row[1] == self.run_id and row[2] == self.claim_lock)

    def _write(self, fn):
        from hermes_cli import kanban_db as kb
        from hermes_cli.kanban_db_connect import connect_closing
        with connect_closing(Path(self.db_path)) as conn, kb.write_txn(conn):
            if not self._lease_ok(conn):
                raise StepLeaseLost(f"kanban run {self.run_id} of {self.task_id} no longer holds its claim")
            return fn(conn)

    def begin(self, step_key: str, kind: str, input_hash: str, *, tool_name: Optional[str] = None) -> int:
        """Record ``started`` (idempotent on ``(run_id, step_key)``); returns the step's seq."""
        replay = replay_class_for(kind, tool_name)

        def _do(conn):
            row = conn.execute(
                "SELECT seq FROM run_steps WHERE run_id = ? AND step_key = ?", (self.run_id, step_key),
            ).fetchone()
            if row is not None:
                return int(row[0])
            seq = int(conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM run_steps WHERE run_id = ?", (self.run_id,),
            ).fetchone()[0])
            conn.execute(
                "INSERT INTO run_steps (run_id, task_id, seq, step_key, kind, tool_name, input_hash, "
                "replay_class, status, claim_lock, created_at) VALUES (?,?,?,?,?,?,?,?,'started',?,?)",
                (self.run_id, self.task_id, seq, step_key, kind, tool_name, input_hash, replay,
                 self.claim_lock, int(time.time())),
            )
            return seq
        return self._write(_do)

    def complete(self, step_key: str, output_ref: str) -> bool:
        """``started`` → ``completed`` with ``output_ref``; False when no such started step."""
        def _do(conn):
            cur = conn.execute(
                "UPDATE run_steps SET status = 'completed', output_ref = ?, completed_at = ? "
                "WHERE run_id = ? AND step_key = ? AND status = 'started'",
                (output_ref, int(time.time()), self.run_id, step_key),
            )
            return cur.rowcount == 1
        return self._write(_do)

    # Agent-facing helpers -----------------------------------------------

    def note_tool_calls(self, assistant_msg: dict) -> None:
        """Remember each call's model-emitted (name, input_hash) from the persisted assistant row."""
        for call_id, name, arguments in _assistant_tool_calls(assistant_msg.get("tool_calls")):
            self._tool_calls[call_id] = (name, tool_call_input_hash(name, arguments))

    def begin_tool(self, call_id: str, name: str, args: Any) -> int:
        noted = self._tool_calls.get(call_id)
        canonical_name, digest = noted if noted else (name, tool_call_input_hash(name, args))
        return self.begin(f"tool:{call_id}", "tool_call", digest, tool_name=canonical_name or name)

    def complete_tool(self, call_id: str, session_id: str, message_uid: str) -> bool:
        return self.complete(f"tool:{call_id}", state_output_ref(session_id, message_uid))

    def begin_llm(self, request_id: str, session_id: str, messages: list) -> int:
        last_uid = None
        for msg in reversed(messages or ()):
            uid = msg.get("message_uid") if isinstance(msg, dict) else None
            if isinstance(uid, str) and uid:
                last_uid = uid
                break
        seq = self.begin(f"llm:{request_id}", "llm_turn", llm_input_hash(session_id, last_uid))
        self._llm_started.add(request_id)
        return seq

    def complete_llm(self, request_id: str, session_id: str, message_uid: Optional[str]) -> bool:
        if request_id not in self._llm_started or not message_uid:
            return False
        self._llm_started.discard(request_id)
        return self.complete(f"llm:{request_id}", state_output_ref(session_id, message_uid))


_RECORDER_ATTR = "_kanban_step_recorder"


def recorder_for(agent) -> Optional[StepRecorder]:
    """The agent's recorder, or None: steps are recorded only for the top-level agent of a
    checkpointing run (delegated children already cannot write the board)."""
    if agent is None or getattr(agent, "_delegate_depth", 0):
        return None
    cached = getattr(agent, _RECORDER_ATTR, None)
    if cached is not None:
        return cached or None
    recorder = StepRecorder.from_env()
    try:
        setattr(agent, _RECORDER_ATTR, recorder if recorder is not None else False)
    except Exception:
        pass
    return recorder


def record_artifact_in_txn(conn, task_id: str, attachment_id: int, stored_path: str) -> None:
    """``artifact`` step for an attachment written under the live bound run, in the caller's txn
    (the attachment insert's). A no-op outside a checkpointing run or for another task."""
    recorder = StepRecorder.from_env()
    if recorder is None or recorder.task_id != task_id or not recorder._lease_ok(conn):
        return
    try:
        digest = blob_sha256(stored_path)
    except OSError:
        logger.warning("kanban artifact step: cannot hash %s; not recorded", stored_path)
        return
    seq = int(conn.execute(
        "SELECT COALESCE(MAX(seq), 0) + 1 FROM run_steps WHERE run_id = ?", (recorder.run_id,),
    ).fetchone()[0])
    now = int(time.time())
    conn.execute(
        "INSERT OR IGNORE INTO run_steps (run_id, task_id, seq, step_key, kind, input_hash, output_ref, "
        "replay_class, status, claim_lock, created_at, completed_at) "
        "VALUES (?,?,?,?,'artifact',?,?,'safe','completed',?,?,?)",
        (recorder.run_id, task_id, seq, f"artifact:{attachment_id}", digest,
         f"attachment:{attachment_id}#sha256={digest}", recorder.claim_lock, now, now),
    )


# ── claim-time eligibility ────────────────────────────────────────────────


def resume_source_for_claim(conn, task_id: str) -> Optional[int]:
    """The run a new claim should resume, or None for a fresh run (spec §3 eligibility). Called
    inside the claim txn BEFORE the new run row exists, so the latest run is the source."""
    task = conn.execute(
        "SELECT assignee, current_step_key, consecutive_failures FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if task is None or int(task["consecutive_failures"] or 0) <= 0:
        return None
    src = conn.execute(
        "SELECT id, profile, step_key, outcome, checkpointing, resume_of_run_id FROM task_runs "
        "WHERE task_id = ? ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    if (src is None or int(src["checkpointing"] or 0) != 1 or src["outcome"] not in RESUMABLE_OUTCOMES
            or src["profile"] != task["assignee"] or src["step_key"] != task["current_step_key"]):
        return None
    # A resume that died before recording its first step (startup crash, OOM) carries no steps of
    # its own, but its source still holds completed steps. Resume that source instead of starting
    # fresh, or those steps (unsafe ones included) would run again. Bounded walk, cycle-safe.
    seen: set[int] = set()
    while src is not None and int(src["id"]) not in seen:
        seen.add(int(src["id"]))
        if conn.execute("SELECT 1 FROM run_steps WHERE run_id = ? LIMIT 1", (src["id"],)).fetchone():
            return int(src["id"])
        if not src["resume_of_run_id"]:
            return None
        src = conn.execute(
            "SELECT id, profile, step_key, outcome, checkpointing, resume_of_run_id FROM task_runs "
            "WHERE id = ? AND task_id = ? AND checkpointing = 1", (src["resume_of_run_id"], task_id),
        ).fetchone()
    return None


# ── resume plan ───────────────────────────────────────────────────────────


class ResumeEscalation(Exception):
    def __init__(self, cause: str, *, seq: Optional[int] = None, tool_name: Optional[str] = None):
        super().__init__(cause)
        self.cause, self.seq, self.tool_name = cause, seq, tool_name


@dataclass
class ResumePlan:
    source_run_id: int
    source_session_id: str  # the source lineage head (tip)
    clone_row_ids: list[int]
    synthetic_calls: list[tuple[str, str]]  # (call_id, tool_name) needing a "not completed" result
    last_completed_seq: int = 0
    reconciled_seqs: list[int] = field(default_factory=list)
    steps: int = 0


def _admitted(conn, task_id: str, run_id: int) -> Optional[dict]:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND run_id = ? AND kind = 'owner_admitted' "
        "ORDER BY id DESC LIMIT 1", (task_id, run_id),
    ).fetchone()
    try:
        return json.loads(row[0]) if row and row[0] else None
    except (TypeError, ValueError):
        return None


def _resolve_holder(state_db):
    """Return the SQLite ``StoreHolder`` behind a ``Persistence`` handle (``authority.persistence``),
    a ``SQLiteStore``, a legacy ``hermes_state.SessionDB``, or a ``StoreHolder`` passed directly."""
    cur = state_db
    for _ in range(4):
        if hasattr(cur, "_read_all") and hasattr(cur, "_execute_write"):
            return cur
        if hasattr(cur, "holder") and callable(cur.holder):
            return cur.holder()
        nxt = getattr(cur, "_store", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def resume_plan(board_conn, state_db, source_run_id: int, *, owner_db_path: str) -> ResumePlan:
    """Prove the source run's history and decide what the resume session gets. Raises
    :class:`ResumeEscalation` on an unavailable source, any divergence, or an unsafe step left
    incomplete without a recorded output. Read-only on both stores."""
    from persistence.sqlite.conversation._store.compression import get_compression_tip
    from persistence.sqlite.conversation._store.messages import _resume_lineage_ids

    holder = _resolve_holder(state_db)
    src = board_conn.execute("SELECT id, task_id FROM task_runs WHERE id = ?", (source_run_id,)).fetchone()
    if src is None:
        raise ResumeEscalation("resume_source_unavailable")
    admitted = _admitted(board_conn, src["task_id"], int(source_run_id))
    if (not admitted or not admitted.get("session_id") or not admitted.get("db")
            or Path(admitted["db"]).resolve() != Path(owner_db_path).resolve()):
        raise ResumeEscalation("resume_source_unavailable")
    if not holder._read_all("SELECT 1 FROM sessions WHERE id = ? LIMIT 1", (admitted["session_id"],)):
        raise ResumeEscalation("resume_source_unavailable")
    tip = get_compression_tip(holder, admitted["session_id"]) or admitted["session_id"]
    lineage = _resume_lineage_ids(holder, tip)
    marks = ",".join("?" * len(lineage))
    rows = holder._read_all(
        f"SELECT id, session_id, role, message_uid, tool_call_id, tool_calls, active FROM messages "
        f"WHERE session_id IN ({marks}) ORDER BY id", tuple(lineage),
    )
    uids = {r["message_uid"] for r in rows if r["message_uid"]}
    results = {r["tool_call_id"] for r in rows if r["role"] == "tool" and r["tool_call_id"]}
    calls: dict[str, tuple[str, str]] = {}  # call_id -> (name, input_hash), from assistant rows
    for r in rows:
        if r["role"] == "assistant" and r["tool_calls"]:
            for call_id, name, arguments in _assistant_tool_calls(r["tool_calls"]):
                calls[call_id] = (name, tool_call_input_hash(name, arguments))

    steps = board_conn.execute(
        "SELECT seq, step_key, kind, tool_name, input_hash, output_ref, replay_class, status "
        "FROM run_steps WHERE run_id = ? ORDER BY seq", (source_run_id,),
    ).fetchall()
    synthetic_ids: set[str] = set()
    reconciled: list[int] = []
    last_completed = 0

    def diverged(step, what):
        raise ResumeEscalation(
            f"resume_diverged: run {source_run_id} step {step['seq']} {step['tool_name'] or step['kind']} ({what})",
            seq=step["seq"], tool_name=step["tool_name"])

    def check_call_hash(step, call_id):
        noted = calls.get(call_id)
        if noted is None:
            diverged(step, "tool call missing from transcript")
        if noted[1] != step["input_hash"]:
            diverged(step, "input_hash mismatch")

    for step in steps:
        kind, key = step["kind"], step["step_key"]
        call_id = key[len("tool:"):] if key.startswith("tool:") else None
        if step["status"] == "completed":
            if kind == "artifact":
                att_id = key[len("artifact:"):]
                att = board_conn.execute(
                    "SELECT 1 FROM task_attachments WHERE id = ?", (att_id,)).fetchone() if att_id.isdigit() else None
                if att is None:
                    diverged(step, "attachment missing")
            else:
                ref = _parse_state_ref(step["output_ref"])
                if ref is None or ref[1] not in uids:
                    diverged(step, "output_ref row missing")
                if kind == "tool_call":
                    check_call_hash(step, call_id)
            last_completed = int(step["seq"])
            continue
        # A step left ``started`` (crash between its two writes).
        if kind != "tool_call":
            continue  # llm_turn: no external effect, the model call simply happens again
        if call_id in results:
            check_call_hash(step, call_id)
            reconciled.append(int(step["seq"]))  # crashed after the flush: it completed
            continue
        if step["replay_class"] == SAFE:
            synthetic_ids.add(call_id)
            continue
        raise ResumeEscalation(
            f"unsafe step incomplete: run {source_run_id} step {step['seq']} {step['tool_name']}",
            seq=step["seq"], tool_name=step["tool_name"])

    # Seed = the head's ACTIVE rows; every call there without a result gets a synthetic one (a call
    # with no step row never ran; a safe call left started did not finish).
    active = [r for r in rows if r["session_id"] == tip and r["active"]]
    answered = {r["tool_call_id"] for r in active if r["role"] == "tool" and r["tool_call_id"]}
    synthetic: list[tuple[str, str]] = []
    step_keys = {s["step_key"]: s for s in steps}
    for r in active:
        if r["role"] != "assistant" or not r["tool_calls"]:
            continue
        for call_id, name, _ in _assistant_tool_calls(r["tool_calls"]):
            if call_id in answered:
                continue
            step = step_keys.get(f"tool:{call_id}")
            if step is not None and step["status"] == "started" and step["replay_class"] != SAFE:
                # A recorded result outside the active head (rotated away) cannot be served here.
                raise ResumeEscalation(
                    f"unsafe step incomplete: run {source_run_id} step {step['seq']} {name}",
                    seq=step["seq"], tool_name=name)
            if step is not None and step["status"] == "completed":
                diverged(step, "completed result not in the active head")
            synthetic.append((call_id, name))
    return ResumePlan(
        source_run_id=int(source_run_id), source_session_id=tip,
        clone_row_ids=[int(r["id"]) for r in active], synthetic_calls=synthetic,
        last_completed_seq=last_completed, reconciled_seqs=reconciled, steps=len(steps),
    )


def seed_resume_session(state_db, new_session_id: str, plan: ResumePlan) -> bool:
    """Copy the proven history into the (still empty) resume session in ONE write, once.

    Idempotent through ``state_meta['kanban_resume_seed:<sid>']``: a retry that restores the
    already-created session finds the marker and seeds nothing. Returns True when it seeded."""
    from agent.tool_dispatch_helpers import make_tool_result_message
    from persistence.sqlite.conversation._store.messages import (
        _clone_message_rows,
        _insert_message_rows,
        _tail_rows_after_watermark,
    )

    holder = _resolve_holder(state_db)
    key = RESUME_SEED_META_PREFIX + new_session_id
    marker = json.dumps({
        "source_run_id": plan.source_run_id, "source_session_id": plan.source_session_id,
        "steps": plan.steps, "last_completed_seq": plan.last_completed_seq,
        "closed_calls": [name for _, name in plan.synthetic_calls],
        "reconciled_seqs": plan.reconciled_seqs,
    }, sort_keys=True)

    def _do(conn):
        if conn.execute("SELECT 1 FROM state_meta WHERE key = ?", (key,)).fetchone():
            return False
        inserted = tool_calls = 0
        if plan.clone_row_ids:
            ids, tool_calls = _tail_rows_after_watermark(
                holder, conn,
                f"SELECT id, tool_calls FROM messages WHERE id IN ({','.join('?' * len(plan.clone_row_ids))}) "
                "ORDER BY id", tuple(plan.clone_row_ids))
            _clone_message_rows(holder, conn, ids, session_id=new_session_id)
            inserted = len(ids)
        synthetic = [make_tool_result_message(name, RESUME_NOT_COMPLETED_TEXT, call_id, effect_disposition="none")
                     for call_id, name in plan.synthetic_calls]
        if synthetic:
            extra, _ = _insert_message_rows(holder, conn, new_session_id, synthetic)
            inserted += extra
        conn.execute(
            "UPDATE sessions SET message_count = COALESCE(message_count, 0) + ?, "
            "tool_call_count = COALESCE(tool_call_count, 0) + ? WHERE id = ?",
            (inserted, tool_calls, new_session_id))
        conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (key, marker))
        return True
    return holder._execute_write(_do)


def resume_seed_marker(state_db, session_id: str) -> Optional[dict]:
    try:
        holder = _resolve_holder(state_db)
        raw = holder.get_meta(RESUME_SEED_META_PREFIX + session_id)
        return json.loads(raw) if raw else None
    except Exception:
        return None


def resume_note(marker: dict) -> str:
    closed = marker.get("closed_calls") or []
    note = (f"[Resume: this run continues kanban run {marker.get('source_run_id')}, which stopped "
            f"unexpectedly. Its transcript above is the recorded history; completed steps through "
            f"step {marker.get('last_completed_seq') or 0} already ran and must not be repeated.")
    if closed:
        note += f" These calls did not complete and have no recorded effect: {', '.join(closed)}."
    return note + " Continue from where it stopped.]"


def escalate_resume(board_conn, task_id: str, new_run_id: int, source_run_id: int, esc: ResumeEscalation) -> bool:
    """Block the card ``needs_input`` (sticky; an operator unblock resets the breaker, so the next
    claim is a fresh run) and record ``resume_escalated``."""
    from hermes_cli import kanban_db as kb
    blocked = kb.block_task(board_conn, task_id, kind="needs_input",
                            reason=f"resume_escalated: {esc.cause}", expected_run_id=new_run_id)
    with kb.write_txn(board_conn):
        kb._append_event(board_conn, task_id, "resume_escalated", {
            "source_run_id": source_run_id, "seq": esc.seq, "tool_name": esc.tool_name, "cause": esc.cause,
        }, run_id=new_run_id)
    return blocked
