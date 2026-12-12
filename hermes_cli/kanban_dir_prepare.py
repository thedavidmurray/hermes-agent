"""Supervise macOS workspace preparation without blocking board ticks."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING

from hermes_cli import kanban_offload
from hermes_platform.host.facts import os_family

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task
    from hermes_cli.kanban_db_workspace import DiskAdmission


_SLOT_COUNT = 2
_OFFER_LIMIT = 16
_PREP_TIMEOUT = 30
_COOLDOWN = 120
_HOLD_EVENT = "dir_preparation_held"
_OWNER_EVENT = "dir_preparing"
_WORKSPACE_KINDS = ("dir", "worktree")


@dataclass(frozen=True)
class Offer:
    database: str
    board: str
    task_id: str
    lane: str
    assignee: str
    workspace_path: str | None
    event_id: int
    mount: str
    limits: dict = field(default_factory=dict)
    kind: str = "dir"
    branch: str | None = None
    anchor: str | None = None
    external_policy: dict | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.board, self.task_id


@dataclass(frozen=True)
class PoolStatus:
    tasks: frozenset[tuple[str, str]] = frozenset()
    busy: int = 0
    overdue: tuple[tuple[int, str, str, float], ...] = ()

    @property
    def available(self) -> bool:
        return self.busy < _SLOT_COUNT


def is_supervised(admission: DiskAdmission, task: Task, spawn_fn) -> bool:
    return (spawn_fn is None and admission.automatic
            and (admission.error is not None or (admission.enabled and admission.external is not None))
            and task.workspace_kind in _WORKSPACE_KINDS and os_family() == "darwin")


def _board_anchor(board: str) -> str | None:
    from hermes_cli import kanban_db as kb

    value = kb.read_board_metadata(board).get("default_workdir")
    return value if isinstance(value, str) else None


def offer(admission: DiskAdmission, task: Task, lane: str) -> Offer:
    """Build an offer from board and config data, without looking up its path."""
    from hermes_cli import kanban_db_workspace as kbw

    if admission.error is not None:
        raise admission.error
    path = task.workspace_path
    kind = task.workspace_kind
    anchor = _board_anchor(admission.slug) if kind == "worktree" and not path else None
    requested = anchor.strip() if anchor is not None else path
    if not isinstance(requested, str) or not (
        Path(requested).is_absolute() or requested == "~" or requested.startswith("~/")
    ):
        raise kbw.DiskAdmissionHold("dir_path_invalid", "workspace or board default must be an absolute directory")
    if kind == "dir" or not (path and kbw._external_allocation(admission.conn, task.id, path)):
        admission._hold_automatic_mount_path(requested)
    last = admission.conn.execute(
        "SELECT id, kind, payload, created_at FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1",
        (task.id,),
    ).fetchone()
    if last and last["kind"] == _hold_event(kind) and last["created_at"] > time.time() - _COOLDOWN:
        from hermes_cli import kanban_db as kb

        held = kb._json_dict(last["payload"])
        if (held.get("lane"), held.get("assignee"), held.get("path")) == (lane, task.assignee, path):
            raise kbw.DiskAdmissionHold(held.get("code") or "dir_preparation_held", "explicit workspace preparation is in cooldown")
    database = admission.conn.execute("PRAGMA database_list").fetchone()[2]
    if not database:
        raise kbw.DiskAdmissionHold("dir_catalogue_unavailable", "explicit workspace requires a local board database")
    policy = admission.external
    return Offer(database, admission.slug, task.id, lane, task.assignee, path,
                 last["id"] if last else 0, str(policy.mount), kind=kind, branch=task.branch_name,
                 anchor=anchor, external_policy={"directory": str(policy.directory),
                                                 "volume_id": policy.volume_id, "min_free": policy.min_free}
                 if kind == "worktree" else None)


def _state_root() -> Path:
    from hermes_cli.kanban_db_connect import _local_catalogue_home

    home = _local_catalogue_home()
    if home is None or home.stat().st_dev != Path("/System/Volumes/Data").stat().st_dev:
        raise OSError("Cannot prove explicit directory preparation state is local")
    return home


def _lease(root: Path, name: str) -> int:
    fd = os.open(root / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError("Explicit preparation lease is not a regular file")
    return fd


def _slot_name(slot: int, kind: str = "dir") -> str:
    return f".{kind}-prepare-{slot}.lock"


def _receipt(root: Path, slot: int, kind: str = "dir") -> Path:
    return root / f".{kind}-prepare-{slot}.json"


def _write_receipt(root: Path, slot: int, candidate: Offer, started: float, state: str) -> None:
    _write_note(_receipt(root, slot, candidate.kind), {"board": candidate.board, "task_id": candidate.task_id,
                                       "started": started, "state": state})


def _write_note(destination: Path, data: dict) -> None:
    fd, name = tempfile.mkstemp(prefix=".dir-prepare.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(data, file)
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _running_slots(root: Path, handles: contextlib.ExitStack, kind: str) -> tuple[PoolStatus, list[tuple[int, int]]]:
    import fcntl

    free, tasks, overdue = [], set(), []
    busy = 0
    for slot in range(_SLOT_COUNT):
        fd = _lease(root, _slot_name(slot, kind))
        handles.callback(os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy += 1
            note = kanban_offload._read_receipt(_receipt(root, slot, kind))
            if not isinstance(note.get("board"), str) or not isinstance(note.get("task_id"), str):
                # An unknown holder could be any candidate. Never duplicate it.
                return PoolStatus(busy=_SLOT_COUNT), []
            tasks.add((note["board"], note["task_id"]))
            started = note.get("started")
            if isinstance(started, (float, int)) and time.monotonic() - started >= _PREP_TIMEOUT:
                overdue.append((slot, note["board"], note["task_id"], started))
        else:
            free.append((slot, fd))
    return PoolStatus(frozenset(tasks), busy, tuple(overdue)), free


def snapshot(kind: str = "dir") -> PoolStatus:
    if os_family() != "darwin":
        return PoolStatus(busy=_SLOT_COUNT)
    try:
        with contextlib.ExitStack() as handles:
            return _running_slots(_state_root(), handles, kind)[0]
    except OSError:
        return PoolStatus(busy=_SLOT_COUNT)


def warn_overdue(kind: str = "dir") -> None:
    """Report a stalled helper once per occupied slot. This never revokes its lease."""
    if os_family() != "darwin":
        return
    import fcntl

    from hermes_cli import kanban_db as kb

    overdue = []
    try:
        root = _state_root()
        pool_lock = f".{kind}-prepare-pool.lock"
        if not (root / pool_lock).is_file():
            return
        with contextlib.ExitStack() as handles:
            gate = _lease(root, pool_lock)
            handles.callback(os.close, gate)
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            status, _ = _running_slots(root, handles, kind)
            for slot, board, task, started in status.overdue:
                marker = root / f".{kind}-prepare-{slot}.warning"
                note = {"board": board, "task_id": task, "started": started}
                if kanban_offload._read_receipt(marker) != note:
                    _write_note(marker, note)
                    overdue.append((board, task))
    except OSError:
        pass
    for board, task in overdue:
        kb._log.warning(
            "Explicit workspace preparation overdue on board %s, card %s (%s). "
            "The held helper retains its slot until it exits.", board, task, kind,
        )


def _popen(candidate: Offer, root: Path, slot: int, lease: int, started: float) -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).absolute().parents[1])
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    with tempfile.TemporaryFile(mode="w+b", dir=root) as payload:
        payload.write(json.dumps(asdict(candidate)).encode())
        payload.seek(0)
        return subprocess.Popen(
            [sys.executable, "-m", "hermes_cli.kanban_dir_prepare", str(slot), str(lease), str(started)],
            cwd="/", env=env, stdin=payload, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=(lease,), start_new_session=True,
        )


def submit(candidates: list[Offer], budget: int) -> tuple[int, str]:
    """Start at most two processes, skipping exact tasks already under supervision."""
    import fcntl

    if budget <= 0 or not candidates:
        return 0, "budget"
    kind = candidates[0].kind
    if kind not in _WORKSPACE_KINDS or any(candidate.kind != kind for candidate in candidates):
        raise ValueError("Workspace offers must target one preparation pool")
    started = 0
    try:
        root = _state_root()
        with contextlib.ExitStack() as handles:
            gate = _lease(root, f".{kind}-prepare-pool.lock")
            handles.callback(os.close, gate)
            fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            status, free = _running_slots(root, handles, kind)
            by_key = {candidate.key: candidate for candidate in candidates}
            choices = (candidate for key, candidate in by_key.items() if key not in status.tasks)
            for (slot, fd), candidate in zip(free[:budget], choices):
                now = time.monotonic()
                _write_receipt(root, slot, candidate, now, "started")
                try:
                    _popen(candidate, root, slot, fd, now)
                except (OSError, ValueError):
                    _write_receipt(root, slot, candidate, now, "start_failed")
                else:
                    started += 1
            if status.overdue:
                return started, "overdue"
            return started, "started" if started else "busy"
    except BlockingIOError:
        return started, "busy"
    except OSError:
        return started, "unavailable"


def _match(conn: sqlite3.Connection, candidate: Offer) -> bool:
    row = conn.execute(
        "SELECT status, assignee, workspace_kind, workspace_path, claim_lock, current_run_id, "
        "worker_pid, claim_expires, branch_name, (SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id=tasks.id) "
        "FROM tasks WHERE id=?", (candidate.task_id,),
    ).fetchone()
    return row is not None and tuple(row) == (
        candidate.lane, candidate.assignee, candidate.kind, candidate.workspace_path, None, None, None, None,
        candidate.branch, candidate.event_id,
    )


def _record_hold(conn, candidate: Offer, code: str, *, settled_run: int | None = None) -> None:
    from hermes_cli import kanban_db as kb

    with kb.write_txn(conn):
        if settled_run is None:
            if not _match(conn, candidate):
                return
        else:
            event = conn.execute(
                "SELECT run_id, kind FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1",
                (candidate.task_id,),
            ).fetchone()
            freshest = kb.get_task(conn, candidate.task_id)
            if (event is None or tuple(event) != (settled_run, f"{candidate.kind}_prepare_failed") or freshest is None
                    or (freshest.status, freshest.assignee) != (candidate.lane, candidate.assignee)):
                return
        kb._append_event(conn, candidate.task_id, _hold_event(candidate.kind), {
            "code": code, "lane": candidate.lane, "assignee": candidate.assignee,
            "path": candidate.workspace_path if settled_run is None else freshest.workspace_path,
        })


def _hold_event(kind: str) -> str:
    return _HOLD_EVENT if kind == "dir" else "worktree_preparation_held"


@dataclass(frozen=True)
class Directory:
    path: Path
    fd: int
    ancestor: os.stat_result
    missing: tuple[str, ...]

    @property
    def identity(self) -> tuple[int, int, list[str]]:
        return self.ancestor.st_dev, self.ancestor.st_ino, [part.casefold() for part in self.missing]


def _physical_path(path: Path) -> str:
    # The Data volume is also visible through macOS firmlinks at the root.
    data = Path("/System/Volumes/Data")
    if path.is_relative_to(data):
        path = Path("/") / path.relative_to(data)
    return str(path).casefold()


@contextlib.contextmanager
def _directory(candidate: Offer, local_device: int):
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    # Resolve the original spelling, including symlinks before '..' handling.
    path = Path(candidate.workspace_path).expanduser().resolve()
    if Path(_physical_path(path)).is_relative_to(Path(_physical_path(Path(candidate.mount)))):
        raise DiskAdmissionHold("dir_external_held", "explicit workspace resolves into the offload volume")
    with _open_directory(path, local_device) as directory:
        yield directory


@contextlib.contextmanager
def _open_directory(path: Path, device: int):
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    missing = []
    anchor = path
    while True:
        try:
            evidence = anchor.lstat()
            break
        except FileNotFoundError:
            missing.append(anchor.name)
            anchor = anchor.parent
    if not stat.S_ISDIR(evidence.st_mode) or evidence.st_dev != device:
        raise DiskAdmissionHold("dir_external_held", "workspace is not on its verified filesystem")
    fd = os.open(anchor, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        if not os.path.samestat(evidence, os.fstat(fd)):
            raise DiskAdmissionHold("dir_identity_changed", "explicit workspace ancestor was replaced")
        yield Directory(path, fd, evidence, tuple(reversed(missing)))
    finally:
        os.close(fd)


def _enter(directory: Directory, authorize) -> os.stat_result:
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    with contextlib.ExitStack() as handles:
        fd = directory.fd
        for name in directory.missing:
            authorize()
            os.mkdir(name, mode=0o777, dir_fd=fd)
            fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=fd)
            handles.callback(os.close, fd)
            if os.fstat(fd).st_dev != directory.ancestor.st_dev:
                raise DiskAdmissionHold("dir_external_held", "explicit workspace crossed the local volume")
        identity = os.fstat(fd)
        if not os.path.samestat(directory.path.stat(), identity):
            raise DiskAdmissionHold("dir_identity_changed", "explicit workspace was replaced before entry")
        authorize()
        os.fchdir(fd)
        return identity


def _may_dispatch(candidate: Offer) -> bool:
    from gateway.kanban_watchers_common import _kanban_dispatch_allowed
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli.update_host_obligation import host_obligation_present
    from hermes_cli.update_lock import update_in_progress

    profiles = kbd._profile_exists_fn()
    return (not update_in_progress(kbd.project_root_str()) and not host_obligation_present()
            and _kanban_dispatch_allowed() and (profiles is None or profiles(candidate.assignee))
            and (candidate.lane != "review" or kbd.review_dispatch_enabled()))


def _live_pilot(conn: sqlite3.Connection, candidate: Offer) -> bool:
    from hermes_cli.kanban_db_workspace import DiskAdmission

    admission = DiskAdmission(conn, candidate.board, dry_run=False)
    policy = admission.external
    if (admission.error is not None or not admission.enabled or policy is None
            or str(policy.mount) != candidate.mount or os_family() != "darwin"):
        return False
    if candidate.kind == "dir":
        return True
    return (candidate.external_policy == {"directory": str(policy.directory), "volume_id": policy.volume_id,
                                         "min_free": policy.min_free}
            and (bool(candidate.workspace_path) or _board_anchor(candidate.board) == candidate.anchor))


def _profile_running(conn, assignee: str) -> int:
    from hermes_cli.kanban_db_connect import running_task_capacity_sql

    return conn.execute(
        "SELECT COUNT(*) FROM tasks WHERE status='running' AND assignee=? "
        f"AND {running_task_capacity_sql(conn)}", (assignee,),
    ).fetchone()[0]


def _within_handoff_capacity(conn, candidate: Offer) -> bool:
    from hermes_cli import kanban_db_dispatch as kbd

    limits, profile_cap = kanban_offload._current_limits(candidate.limits)
    board_cap, host_cap = limits["max_spawn"], limits["max_in_progress"]
    local = kbd.count_running_tasks(conn)
    return ((board_cap is None or local <= board_cap)
            and (host_cap is None or local + kbd.count_running_tasks_other_boards(candidate.board) <= host_cap)
            and (profile_cap is None or _profile_running(conn, candidate.assignee) <= profile_cap)
            and kbd._memory_pressure_level() != "critical")


def _check_time(started: float) -> None:
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    if time.monotonic() - started >= _PREP_TIMEOUT:
        raise DiskAdmissionHold("dir_preparation_overdue", "explicit workspace preparation exceeded its deadline")


def _writer_receipts(db, keys: tuple[str, int, int, str]):
    """Read exact known aliases and live legacy rows separately from physical I/O."""
    return db.execute(
        "SELECT t.id, t.workspace_path, t.status, e.run_id AS receipt_run "
        "FROM tasks t LEFT JOIN task_events e ON e.task_id=t.id AND e.kind IN (?, 'worktree_preparing') AND "
        "CASE WHEN json_valid(e.payload) THEN (json_extract(e.payload, '$.key')=? OR "
        "(json_extract(e.payload, '$.device')=? AND json_extract(e.payload, '$.inode')=? "
        "AND json_extract(e.payload, '$.missing')=json(?))) ELSE 0 END "
        "WHERE e.id IS NOT NULL OR t.status='running'",
        (_OWNER_EVENT, *keys),
    ).fetchall()


def _has_writer(conn, reads, candidate: Offer, directory: Directory, started: float) -> bool:
    from hermes_cli import kanban_db_workspace as kbw

    device, inode, missing = directory.identity
    path_key = _physical_path(directory.path)
    if kbw._task_has_workspace_owner(conn, candidate.task_id):
        return True
    for db, _ in reads:
        db.row_factory = sqlite3.Row
        # Existing exact raw aliases with finishing workers still own their workspace.
        regular = db.execute(
            "SELECT id FROM tasks WHERE workspace_path IN (?, ?) AND status != 'running'",
            (str(directory.path), candidate.workspace_path),
        ).fetchall()
        for row in regular:
            if kbw._task_has_workspace_owner(db, row["id"]):
                return True
        for row in _writer_receipts(db, (path_key, device, inode, json.dumps(missing))):
            _check_time(started)
            if row["receipt_run"] is not None:
                if row["status"] == "running" or kbw._task_has_workspace_owner(db, row["id"]):
                    return True
                continue
            if db is conn and row["id"] == candidate.task_id:
                continue
            path = row["workspace_path"]
            if not path:
                continue
            other = Path(path).expanduser().resolve()
            if _physical_path(other) == path_key:
                return True
            if not missing:
                try:
                    if os.path.samestat(other.stat(), directory.ancestor):
                        return True
                except FileNotFoundError:
                    continue
    return False


def _claim(conn, candidate: Offer, directory: Directory, root: Path, started: float):
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd
    from hermes_cli import kanban_db_workspace as kbw

    limits, profile_cap = kanban_offload._current_limits(candidate.limits)
    if not _may_dispatch(candidate) or not _live_pilot(conn, candidate):
        raise kbw.DiskAdmissionHold("dir_dispatch_paused", "explicit workspace dispatch is paused or changed")
    fingerprint = kbd._process_fingerprint(os.getpid())
    if fingerprint is None:
        raise kbw.DiskAdmissionHold("dir_worker_identity", "cannot register the explicit preparation process")
    with kbc._board_catalogue_gate(root) as gate:
        if gate is None:
            raise kbw.DiskAdmissionHold("dir_catalogue_busy", "board catalogue is busy")
        catalogue_generation = kbc._board_catalogue_generation(gate)
    with kbw._scratch_board_observations(conn, candidate.task_id, directory.path,
                                         local_device=root.stat().st_dev) as (boards, reads):
        if _has_writer(conn, reads, candidate, directory, started):
            raise kbw.DiskAdmissionHold("dir_writer_held", "another task may still write this explicit directory")
        if candidate.kind == "worktree":
            kbw.DiskAdmission(conn, candidate.board, dry_run=False)._require_internal()
        may_spawn, _ = kbd._tick_spawn_budget(conn, kbd.DispatchResult(), board=candidate.board, **limits)
        if not may_spawn:
            raise kbw.DiskAdmissionHold("dir_dispatch_capacity", "no current capacity for this explicit directory")
        if not _may_dispatch(candidate):
            raise kbw.DiskAdmissionHold("dir_dispatch_paused", "dispatch was paused during directory verification")
        with kbc._board_catalogue_gate(root) as gate, kbc._dispatch_tick_lock(Path(candidate.database)) as held:
            if gate is None or not held or kbc._board_catalogue_generation(gate) != catalogue_generation:
                raise kbw.DiskAdmissionHold("dir_catalogue_busy", "board catalogue changed during directory verification")
            with kbw._disk_admission_lock(), kbw._scratch_claim_fence(
                conn, boards, reads, rescan_boards=False,
            ) as unchanged:
                _check_time(started)
                if not unchanged or not _match(conn, candidate):
                    return None
                if (not kb._parents_satisfied(conn, candidate.task_id)
                        or kbd.check_respawn_guard(conn, candidate.task_id, lane=candidate.lane) is not None):
                    return None
                if profile_cap is not None and _profile_running(conn, candidate.assignee) >= profile_cap:
                    raise kbw.DiskAdmissionHold("dir_profile_capacity", "profile already has its allowed workers")
                now = int(time.time())
                expires = now + kb._resolve_claim_ttl_seconds(candidate.limits["ttl_seconds"])
                run = kb._claim_and_open_run(
                    conn, candidate.task_id, candidate.lane, kb._claimer_id(), expires, now,
                    expect_assignee=candidate.assignee, event_extra={"source_status": candidate.lane},
                )
                if run is None:
                    return None
                pid = os.getpid()
                conn.execute("UPDATE tasks SET worker_pid=?, worker_started_at=? WHERE id=?",
                             (pid, fingerprint, candidate.task_id))
                conn.execute("UPDATE task_runs SET worker_pid=?, worker_started_at=? WHERE id=?",
                             (pid, fingerprint, run))
                device, inode, missing = directory.identity
                kind = _OWNER_EVENT if candidate.kind == "dir" else "worktree_preparing"
                kb._append_event(conn, candidate.task_id, kind, {
                    "key": _physical_path(directory.path), "path": str(directory.path),
                    "device": device, "inode": inode, "missing": missing, "pid": pid,
                }, run_id=run)
                return kb.get_task(conn, candidate.task_id), fingerprint, kanban_offload._task_generation(
                    conn, candidate.task_id,
                )


def _launch(conn, candidate: Offer, directory: Directory, root: Path, started: float, slot: int) -> str:
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as kbd, kanban_db_workspace as kbw

    claim = _claim(conn, candidate, directory, root, started)
    if claim is None:
        return "superseded"
    task, fingerprint, generation = claim
    try:
        _check_time(started)
        if Path(candidate.workspace_path).expanduser().resolve() != directory.path:
            raise kbw.DiskAdmissionHold("dir_identity_changed", "explicit workspace changed before preparation")
        def authorize():
            _check_time(started)
            if not _may_dispatch(candidate):
                raise kbw.DiskAdmissionHold("dir_dispatch_paused", "dispatch was paused during directory preparation")
            kanban_offload._require_current_claim(conn, task, generation=generation, workspace_kind="dir")

        identity = _enter(directory, authorize)
        authorize()
        if candidate.lane == "review":
            task.skills = list(dict.fromkeys([*(task.skills or ()), "sdlc-review"]))
        cmd, env = kbd._worker_launch_command(task, str(directory.path), board=candidate.board)
        with kbd._open_worker_log(task, candidate.board) as log:
            if (not os.path.samestat(identity, os.stat("."))
                    or not os.path.samestat(identity, Path(candidate.workspace_path).expanduser().stat())):
                raise kbw.DiskAdmissionHold("dir_identity_changed", "explicit workspace changed before handoff")
            _check_time(started)
            if (not _within_handoff_capacity(conn, candidate) or not _may_dispatch(candidate)
                    or not _live_pilot(conn, candidate)):
                raise kbw.DiskAdmissionHold("dir_dispatch_paused", "dispatch was stopped before worker handoff")
            with kb.write_txn(conn):
                kanban_offload._require_current_claim(conn, task, generation=generation, workspace_kind="dir")
                conn.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (str(directory.path), task.id))
                task.workspace_path = str(directory.path)
                kb._append_event(conn, task.id, "spawned", {
                    "pid": os.getpid(), "started_at": fingerprint, "phase": "dir_handoff",
                }, run_id=task.current_run_id)
                generation = kanban_offload._task_generation(conn, task.id)
            _write_receipt(root, slot, candidate, started, "handoff")
            with open(os.devnull, "rb") as stdin:
                os.dup2(stdin.fileno(), 0)
            _check_time(started)
            kanban_offload._require_current_claim(conn, task, generation=generation, workspace_kind="dir")
            kb._fire_worker_spawned_hook(conn, task, str(directory.path), os.getpid(), board=candidate.board)
            if not _may_dispatch(candidate):
                raise kbw.DiskAdmissionHold("dir_dispatch_paused", "dispatch stopped after launch observation")
            _check_time(started)
            kanban_offload._require_current_claim(conn, task, generation=generation, workspace_kind="dir")
            kanban_offload._exec_worker(cmd, env, log)
        return "handoff"
    except Exception as exc:
        code = exc.code if isinstance(exc, kbw.DiskAdmissionHold) else "dir_bootstrap_failed"
        if kanban_offload._finish_preparation(
            conn, task, candidate.lane, code, failure=exc, workspace_kind="dir",
        ):
            _record_hold(conn, candidate, code, settled_run=task.current_run_id)
        return "held"


def run(candidate: Offer, slot: int, lease: int, started: float) -> None:
    """Child boundary: validate the inherited local slot before any workspace operation."""
    import fcntl

    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_workspace as kbw

    root = _state_root()
    if candidate.kind not in _WORKSPACE_KINDS or slot not in range(_SLOT_COUNT) or not os.path.samestat(
        os.stat(root / _slot_name(slot, candidate.kind), follow_symlinks=False), os.fstat(lease),
    ):
        return
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(lease, False)
    if (candidate.lane not in {"ready", "review"}
            or kb.kanban_db_path(board=candidate.board) != Path(candidate.database)
            or kbc._catalogue_home_for(Path(candidate.database)) != root):
        return
    state = "superseded"
    with kbc.connect_closing(Path(candidate.database)) as conn:
        try:
            _check_time(started)
            if _match(conn, candidate) and _may_dispatch(candidate) and _live_pilot(conn, candidate):
                if candidate.kind == "worktree":
                    from hermes_cli import kanban_worktree_prepare

                    state = kanban_worktree_prepare.launch(conn, candidate, root, started, slot, lease)
                else:
                    with _directory(candidate, root.stat().st_dev) as directory:
                        state = _launch(conn, candidate, directory, root, started, slot)
        except (kbw.DiskAdmissionHold, OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            state = "held"
            code = exc.code if isinstance(exc, kbw.DiskAdmissionHold) else "dir_lookup_failed"
            _record_hold(conn, candidate, code)
    _write_receipt(root, slot, candidate, started, state)


if __name__ == "__main__":
    import hermes_bootstrap

    run(Offer(**json.load(sys.stdin)), int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
