"""Centralized resume-time guard for Kanban-owned sessions (#68779) — the ONE place that
decides whether a Kanban worker transcript may resume as an ordinary session.

A Kanban dispatcher worker transcript must never continue as a write-capable ordinary
CLI / Desktop / TUI session: the resumed process carries none of the dispatcher-granted
ownership env (``HERMES_KANBAN_TASK`` / ``HERMES_KANBAN_RUN_ID`` / ``HERMES_KANBAN_BOARD`` /
``HERMES_KANBAN_CLAIM_LOCK``), so the board cannot observe or supervise it — and unblocking
the card can then dispatch a second writer into the same workspace. Every surface that makes
a resumed session WRITE-CAPABLE asks this guard before loading history:

- interactive CLI ``--resume`` / ``-c`` (``HermesCLI._preload_resumed_session``),
- mid-chat ``/resume`` / ``/sessions <id>`` (``_handle_resume_command``),
- gateway ``session.resume`` — Desktop session history and the TUI picker
  (``tui_gateway/methods_session.py``).

Detection is persisted provenance (``sessions.is_kanban_owned``, or a store client's
``is_kanban_owned_session``: the session row's ``kanban`` source, checked across the compression
lineage a resume would materialize) plus
dispatch-time env for the exemption: a process that itself holds ``HERMES_KANBAN_TASK`` is a
dispatcher-owned run — the one legitimate supervised continuation — and may proceed.
"""

import logging
import os

logger = logging.getLogger(__name__)


_CLAIM_PINS = ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
               "HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB")


def _session_env():
    try:
        from gateway.session_context import get_session_env
    except ImportError:  # no gateway context (plain CLI child) — read the process env
        get_session_env = os.environ.get
    return get_session_env


def _durable_steps_enabled() -> bool:
    try:
        from hermes_cli.kanban_run_steps import durable_steps_enabled
        return durable_steps_enabled()
    except Exception:
        return False


def _admitted_sessions(db_path: str, task_id: str, run_id: int) -> set[str]:
    """``owner_admitted.session_id`` of the run and of the run it resumes (read-only)."""
    import json
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        runs = [run_id]
        row = conn.execute("SELECT resume_of_run_id FROM task_runs WHERE id = ? AND task_id = ?",
                           (run_id, task_id)).fetchone()
        if row and row[0] is not None:
            runs.append(int(row[0]))
        sessions = set()
        for rid in runs:
            ev = conn.execute(
                "SELECT payload FROM task_events WHERE task_id = ? AND run_id = ? AND kind = 'owner_admitted' "
                "ORDER BY id DESC LIMIT 1", (task_id, rid)).fetchone()
            sid = (json.loads(ev[0]) or {}).get("session_id") if ev and ev[0] else None
            if sid:
                sessions.add(str(sid))
        return sessions


def _supervised_claim_owns(db, session_id, claim) -> bool:
    """Durable-steps exemption (spec §4): every pin present, the claim live and unexpired, and the
    session's conversation root is the run's own admitted session or its resume source's. Any
    missing pin, mismatch or read error refuses."""
    if any(not claim.get(pin) for pin in _CLAIM_PINS) or not str(claim["HERMES_KANBAN_RUN_ID"]).isdigit():
        return False
    try:
        from agent.kanban_turn_recovery import worker_claim_is_live
        if not worker_claim_is_live(task_id=claim["HERMES_KANBAN_TASK"], db_path=claim["HERMES_KANBAN_DB"],
                                    run_id=claim["HERMES_KANBAN_RUN_ID"],
                                    claim_lock=claim["HERMES_KANBAN_CLAIM_LOCK"], verify_pid=False):
            return False
        admitted = _admitted_sessions(claim["HERMES_KANBAN_DB"], claim["HERMES_KANBAN_TASK"],
                                      int(claim["HERMES_KANBAN_RUN_ID"]))
        if not admitted or not session_id:
            return False
        if hasattr(db, "get_conversation_root"):
            root = db.get_conversation_root(session_id)
        else:
            from hermes_cli.kanban_run_steps import _resolve_holder
            from persistence.sqlite.conversation._store.messages import get_conversation_root
            root = get_conversation_root(_resolve_holder(db), session_id)
        return root in admitted or session_id in admitted
    except Exception:
        logger.warning("kanban resume ownership check failed for %s (refusing)", session_id, exc_info=True)
        return False


def _dispatcher_owned_run(db=None, session_id=None, claim=None) -> bool:
    """This process holds a dispatcher-granted Kanban run, the one legitimate supervised
    continuation of a worker transcript, so it is exempt from the guard.

    With ``kanban.durable_steps`` off (the default) the grant is ``HERMES_KANBAN_TASK`` alone,
    exactly what ``_default_spawn`` injects into worker children. With it on, the exemption
    needs the full live claim (``_supervised_claim_owns``). ``claim`` defaults to the env pins."""
    get_session_env = _session_env()
    if not _durable_steps_enabled():
        task = claim.get("HERMES_KANBAN_TASK") if claim is not None else get_session_env("HERMES_KANBAN_TASK", "")
        return bool(str(task or "").strip())
    if claim is None:
        claim = {pin: str(get_session_env(pin, "") or "").strip() for pin in _CLAIM_PINS}
    return _supervised_claim_owns(db, session_id, claim)


def kanban_resume_refusal(db, session_id: str, *, persistence=None):
    """Human-readable refusal reason when ``session_id`` is a Kanban-owned session that must
    NOT resume as an ordinary write-capable session, or ``None`` when the resume may proceed.

    With *persistence* the storage interface classifies and *db* is not read; otherwise *db*'s
    ``is_kanban_owned_session`` does. Fails open ONLY for a store that cannot classify at all (a
    probe error must never block an ordinary session); a POSITIVE kanban-provenance match always
    refuses. Read failures are logged, not surfaced to the user as success.
    """
    if not session_id:
        return None
    if _dispatcher_owned_run(persistence if persistence is not None else db, session_id):
        return None
    if persistence is None and getattr(db, "is_kanban_owned_session", None) is None:
        inner = getattr(db, "_store", None)
        if getattr(getattr(inner, "sessions", None), "is_kanban_owned", None) is not None:
            persistence = inner
    probe = getattr(db, "is_kanban_owned_session", None) if persistence is None else None
    if persistence is None and probe is None:  # lightweight adaptor DB without the method — cannot classify
        return None
    try:
        owned = probe(session_id) if probe is not None else persistence.sessions.is_kanban_owned(session_id)
    except Exception:
        # Deliberate fail-open boundary: an ordinary session must never be blocked by a
        # broken probe, so classify as unknown and log the full traceback for diagnosis.
        logger.warning("kanban resume probe failed for %s (proceeding unclassified)",
                       session_id, exc_info=True)
        return None
    # Strict True: the store answers a real bool; anything else (a test double, an adaptor
    # quirk) is treated as unclassified, keeping the guard open for every non-worker store.
    if owned is not True:
        return None
    from agent.i18n import t
    return t("cli.resume.kanban_owned", session_id=session_id)
