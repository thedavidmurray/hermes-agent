"""Run one automatic external workspace bootstrap outside board ticks."""

from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task
    from hermes_cli.kanban_db_workspace import DiskAdmission, _ExternalWorkspace


_PROBE_LIMIT_SECONDS = 30
_RECHECK_SECONDS = 120
_LEASE_NAME = ".offload-inspection.lock"
_RECEIPT_NAME = "offload-inspection.json"


@dataclass(frozen=True)
class OffloadInspection:
    """An inspection or launch offer for an exact unclaimed scratch task."""

    directory: str
    database: str
    board: str
    task_id: str
    assignee: str
    lane: str
    event_id: int
    workspace_path: str | None
    mount: str
    volume_directory: str
    volume_id: str
    min_free: int
    ownership: dict | None
    launch: dict | None = None
    canary_task_id: str | None = None

    @property
    def receipt(self) -> Path:
        return Path(self.directory) / _RECEIPT_NAME


@dataclass(frozen=True)
class _RetainedOwner:
    allocation: tuple
    runs: tuple[tuple, ...]
    events: tuple[tuple, ...]


def canary_settings(raw: object, profile_external: object) -> tuple[dict, str | None]:
    """A one-task pilot lives entirely in its board metadata."""
    settings = {} if raw is None else raw
    if not isinstance(settings, dict):
        raise ValueError("board external_scratch must be a mapping")
    if isinstance(profile_external, dict) and "canary_task_id" in profile_external:
        raise ValueError("canary_task_id belongs in board.json external_scratch")
    if "canary_task_id" not in settings:
        return settings, None
    selector = settings["canary_task_id"]
    if not isinstance(selector, str) or re.fullmatch(r"t_[0-9a-f]{8}", selector) is None:
        raise ValueError("board external_scratch.canary_task_id requires one exact task ID")
    if profile_external is not None:
        raise ValueError("unset the profile-wide external_scratch target before starting a board canary")
    return settings, selector


def requested_on_mount(requested: str | None, mount: Path) -> bool:
    """Classify a path spelling without probing a potentially stalled mount."""
    from hermes_cli.kanban_db_workspace import _path_key
    from hermes_platform.host.facts import os_family

    if not isinstance(requested, str) or not requested:
        return False
    path = Path(requested)
    if path.parts[:1] == ("~",):
        path = Path.home().joinpath(*path.parts[1:])
    if not path.is_absolute():
        return False
    paths = (_path_key(path), _path_key(os.path.normpath(path)))
    mount_key = _path_key(mount)
    if os_family() == "darwin":
        paths = tuple("/" + path.lstrip("/").casefold() for path in paths)
        mount_key = "/" + mount_key.lstrip("/").casefold()
    return any(Path(path).is_relative_to(Path(mount_key)) for path in paths)


def fresh_scratch_policy(admission: DiskAdmission, task_id: str, kind: str, path: str | None) -> _ExternalWorkspace | None:
    if (admission.error is not None or not admission.enabled or kind != "scratch" or path is not None
            or admission.canary_task_id not in (None, task_id)):
        return None
    return admission.canary_policy or admission.external


def offer(admission: DiskAdmission, task: Task, lane: str) -> OffloadInspection | None:
    """Select only a known, policy-owned scratch placement, without touching its mount."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold, _WorkspacePlacement

    if admission.error is not None or os.name != "posix" or task.workspace_kind != "scratch" or not task.assignee:
        return None
    placement = _WorkspacePlacement("scratch", task.workspace_path, admission.board, task.id)
    try:
        owned = admission._existing_placement(placement)
    except DiskAdmissionHold:
        return None
    policy = (admission.external or admission.canary_policy or placement.external
              if owned else fresh_scratch_policy(admission, task.id, "scratch", task.workspace_path))
    if policy is None:
        return None
    database = admission.conn.execute("PRAGMA database_list").fetchone()[2]
    if not database:
        return None
    event_id = admission.conn.execute(
        "SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id = ?", (task.id,),
    ).fetchone()[0]
    return OffloadInspection(
        str(kb.kanban_home() / "kanban"), database, policy.board, task.id, task.assignee, lane,
        event_id, task.workspace_path, str(policy.mount), str(policy.directory),
        policy.volume_id, policy.min_free, placement.ownership,
        canary_task_id=None if owned else admission.canary_task_id,
    )


def _read_receipt(path: Path) -> dict:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as record:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                value = json.loads(record.read(8192))
                if isinstance(value, dict):
                    return value
    except (OSError, ValueError):
        pass  # No readable receipt confers no authority.
    return {}


def for_launch(
    request: OffloadInspection, *, max_spawn: int | None, max_in_progress: int | None,
    per_profile_cap: int | None, ttl_seconds: int | None,
) -> OffloadInspection:
    from hermes_platform.host.facts import os_family

    if os_family() != "darwin" or (request.workspace_path is None) != (request.ownership is None):
        return request
    return replace(request, launch={
        "max_spawn": max_spawn, "max_in_progress": max_in_progress,
        "per_profile_cap": per_profile_cap, "ttl_seconds": ttl_seconds,
    })


def _write_receipt(request: OffloadInspection, state: str, started: float, *, code: str | None = None) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".offload-inspection-", dir=request.directory)
    try:
        with os.fdopen(fd, "w") as record:
            json.dump({
                "board": request.board, "task_id": request.task_id, "event_id": request.event_id,
                "state": state, "code": code, "started": started, "observed": time.monotonic(),
            }, record)
        os.replace(temporary, request.receipt)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _popen(request: OffloadInspection, lease: int, started: float) -> subprocess.Popen:
    # The dispatcher starts the helper at a local cwd. A launch needs the same
    # profile-scoped environment construction as the ordinary worker invocation.
    # A read-only inspection has no reason to inherit model credentials.
    allowed = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "HERMES_HOME",
               "HERMES_RUNTIME_DIR")
    env = dict(os.environ) if request.launch else {key: os.environ[key] for key in allowed if key in os.environ}
    env["PYTHONPATH"] = str(Path(__file__).absolute().parents[1])
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    with tempfile.TemporaryFile(mode="w+b", dir=request.directory) as payload:
        payload.write(json.dumps(asdict(request)).encode())
        payload.seek(0)
        return subprocess.Popen(
            [sys.executable, "-m", "hermes_cli.kanban_offload", str(lease), str(started)],
            cwd="/", env=env, stdin=payload, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, pass_fds=(lease,), start_new_session=True,
        )


def inspect_next(request: OffloadInspection) -> str:
    """Start without waiting, or observe the current host-wide inspection."""
    if os.name != "posix":
        return "unavailable"
    import fcntl

    try:
        lease = os.open(
            Path(request.directory) / _LEASE_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600,
        )
        try:
            if not stat.S_ISREG(os.fstat(lease).st_mode):
                return "unavailable"
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                previous = _read_receipt(request.receipt)
                started = previous.get("started")
                if isinstance(started, (int, float)) and time.monotonic() - started >= _PROBE_LIMIT_SECONDS:
                    return "overdue"
                return "busy"
            now = time.monotonic()
            previous = _read_receipt(request.receipt)
            observed = previous.get("observed")
            same_offer = (previous.get("board"), previous.get("task_id"), previous.get("event_id")) == (
                request.board, request.task_id, request.event_id,
            )
            state = previous.get("state")
            ready_for_another = (not same_offer and request.launch is not None
                                 and state in {"handoff", "verified", "superseded"})
            if (isinstance(observed, (int, float)) and 0 <= now - observed < _RECHECK_SECONDS
                    and not ready_for_another):
                if same_offer and state == "started":
                    # Acquiring the lease proves that the original helper released it.
                    started = previous.get("started", now)
                    _write_receipt(request, "failed", started, code="helper_left_no_receipt")
                    return "failed"
                if same_offer and state in {"failed", "held", "overdue", "verified", "superseded", "handoff"}:
                    return state
                return "cooldown"
            _write_receipt(request, "started", now)
            try:
                _popen(request, lease, now)
            except (OSError, ValueError):
                _write_receipt(request, "failed", now, code="helper_start")
                return "failed"
            return "started"
        finally:
            # Never LOCK_UN: the child shares this open file description.
            os.close(lease)
    except OSError:
        return "unavailable"


def _current_offer(request: OffloadInspection) -> bool:
    database = Path(request.database)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
        return _offer_matches(conn, request)


def _offer_matches(conn: sqlite3.Connection, request: OffloadInspection) -> bool:
    row = conn.execute(
        """SELECT status, assignee, workspace_kind, workspace_path, claim_lock, current_run_id,
                  worker_pid, claim_expires,
                  (SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id=tasks.id)
           FROM tasks WHERE id=?""", (request.task_id,),
    ).fetchone()
    return row is not None and tuple(row) == (
        request.lane, request.assignee, "scratch", request.workspace_path, None, None,
        None, None, request.event_id,
    )


def _retained_owner(
    conn: sqlite3.Connection, request: OffloadInspection, *, run_id: int | None = None,
    spawned_event: int | None = None,
) -> _RetainedOwner:
    """Freeze the exact allocation and all prior attempt evidence using local SQL only."""
    from hermes_cli import kanban_db as kb, kanban_db_workspace as kbw

    allocation = conn.execute(
        "SELECT id, run_id, payload FROM task_events WHERE task_id=? AND kind=? ORDER BY id DESC LIMIT 1",
        (request.task_id, kbw._EXTERNAL_ALLOCATION),
    ).fetchone()
    if allocation is None or kb._json_dict(allocation[2]) != request.ownership:
        raise kbw.DiskAdmissionHold("workspace_changed", "retained allocation receipt changed")
    runs = tuple(map(tuple, conn.execute(
        "SELECT id, status, ended_at, claim_expires, claim_lock, worker_pid, worker_started_at "
        "FROM task_runs WHERE task_id=? AND id IS NOT ? ORDER BY id", (request.task_id, run_id),
    )))
    events = tuple(map(tuple, conn.execute(
        "SELECT id, run_id, kind, payload FROM task_events WHERE task_id=? AND id IS NOT ? "
        f"AND kind IN {kbw._WORKSPACE_OWNER_EVENTS_SQL} ORDER BY id", (request.task_id, spawned_event),
    )))
    return _RetainedOwner(tuple(allocation), runs, events)


def _require_retained_idle(
    conn: sqlite3.Connection, request: OffloadInspection, owner: _RetainedOwner, *,
    run_id: int | None = None, check_sharing: bool = False,
) -> None:
    from hermes_cli import kanban_db as kb, kanban_db_workspace as kbw

    if _retained_owner(conn, request, run_id=run_id) != owner:
        raise kbw.DiskAdmissionHold("workspace_changed", "retained owner evidence changed")
    run_ids = {run[0] for run in owner.runs}
    allocation_run = owner.allocation[1]
    host = kb._host_prefix()
    unsettled = any(
        status == "running" or type(ended) is not int or ended <= 0 or expires is not None
        or (lock is not None and (not isinstance(lock, str) or not lock.startswith(host)))
        or (rid == allocation_run and lock is None)
        for rid, status, ended, expires, lock, *_ in owner.runs
    )
    if (unsettled or (allocation_run is not None and allocation_run not in run_ids)
            or any(event[1] not in run_ids for event in owner.events)
            or kbw._task_has_workspace_owner(conn, request.task_id, except_run_id=run_id)):
        raise kbw.DiskAdmissionHold("external_owner_held", "retained workspace owner has not settled")
    if check_sharing and kbw._workspace_in_use_by_other(
        conn, request.task_id, request.workspace_path, scratch_lifetime=True,
    ) is not None:
        raise kbw.DiskAdmissionHold("external_owner_held", "retained workspace may have another task owner")


def _claim_current(conn: sqlite3.Connection, task: Task, *, workspace_kind: str = "scratch") -> bool:
    row = conn.execute(
        "SELECT 1 FROM tasks t JOIN task_runs r ON r.id=t.current_run_id AND r.task_id=t.id "
        "WHERE t.id=? AND t.status='running' AND t.current_run_id=? AND t.claim_lock=? "
        "AND t.worker_pid=? AND t.assignee=? AND t.workspace_kind=? AND t.workspace_path IS ? "
        "AND (? != 'worktree' OR t.branch_name IS ?) "
        "AND r.status='running' AND r.ended_at IS NULL AND r.claim_lock=t.claim_lock "
        "AND r.worker_pid=t.worker_pid AND r.worker_started_at=t.worker_started_at",
        (task.id, task.current_run_id, task.claim_lock, os.getpid(), task.assignee,
         workspace_kind, task.workspace_path, workspace_kind,
         task.branch_name if workspace_kind == "worktree" else None),
    ).fetchone()
    return row is not None


def _check_deadline(started: float) -> None:
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    if time.monotonic() - started >= _PROBE_LIMIT_SECONDS:
        raise DiskAdmissionHold("external_inspection_overdue", "external bootstrap exceeded its deadline")


def _current_limits(captured: dict) -> tuple[dict, int | None]:
    from gateway.kanban_watchers_dispatcher import _live_caps, _UntrustedCapRead
    from hermes_cli.config import load_config_readonly
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    try:
        live = _live_caps(load_config_readonly)
    except _UntrustedCapRead as exc:
        raise DiskAdmissionHold("external_dispatch_held", "cannot validate current concurrency limits") from exc
    limits = {}
    for old, new in (("max_spawn", "max_spawn"), ("max_in_progress", "max_in_progress"),
                     ("per_profile_cap", "max_in_progress_per_profile")):
        values = [value for value in (captured[old], live[new]) if value is not None]
        limits[old] = min(values) if values else None
    return {key: limits[key] for key in ("max_spawn", "max_in_progress")}, limits["per_profile_cap"]


def _task_generation(conn: sqlite3.Connection, task_id: str) -> int:
    return conn.execute(
        "SELECT COALESCE(MAX(id), 0) FROM task_events WHERE task_id=?", (task_id,),
    ).fetchone()[0]


def _require_current_claim(
    conn, task: Task, *, generation: int | None = None, workspace_kind: str = "scratch",
) -> None:
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    if (not _claim_current(conn, task, workspace_kind=workspace_kind)
            or (generation is not None and _task_generation(conn, task.id) != generation)):
        raise DiskAdmissionHold("workspace_changed", "offload claim changed before handoff")
    if workspace_kind in {"dir", "worktree"}:
        row = conn.execute("SELECT claim_expires FROM tasks WHERE id=?", (task.id,)).fetchone()
        if row is None or row[0] is None or row[0] <= int(time.time()):
            raise DiskAdmissionHold("workspace_changed", "explicit workspace claim expired before handoff")


def _current_scratch_policy(admission: DiskAdmission, request: OffloadInspection, policy: _ExternalWorkspace) -> bool:
    if admission.error or not admission.enabled:
        return False
    if request.ownership is not None:
        return (admission.external or admission.canary_policy) == policy
    return (admission.canary_task_id == request.canary_task_id
            and fresh_scratch_policy(admission, request.task_id, "scratch", request.workspace_path) == policy)


def _authorize_canary(conn, request, policy) -> None:
    from hermes_cli.kanban_db_workspace import DiskAdmission, DiskAdmissionHold

    if request.canary_task_id is not None and not _current_scratch_policy(
        DiskAdmission(conn, request.board, dry_run=False), request, policy,
    ):
        raise DiskAdmissionHold("external_dispatch_held", "external canary selection changed during preparation")


def _claim_external(
    conn, request: OffloadInspection, policy: _ExternalWorkspace, started: float, lease: int,
    owner: _RetainedOwner | None, identity: os.stat_result | None,
):
    from gateway.kanban_watchers_common import _kanban_dispatch_allowed
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd
    from hermes_cli import kanban_db_workspace as kbw

    limits = request.launch
    if not _kanban_dispatch_allowed() or (request.lane == "review" and not kbd.review_dispatch_enabled()):
        return None
    caps, cap = _current_limits(limits)
    admission = kbw.DiskAdmission(conn, request.board, dry_run=False)
    if not _current_scratch_policy(admission, request, policy):
        return None
    pid = os.getpid()
    fingerprint = kbd._process_fingerprint(pid)
    if fingerprint is None:
        return None
    lock = kb._claimer_id()
    ttl = kb._resolve_claim_ttl_seconds(limits["ttl_seconds"])
    path = policy.root / request.task_id
    if owner is not None:
        kbw._require_external_no_file_holders(str(path), code="external_owner_held", offload_lease=lease)

    # Sample capacity and ownership before locking. The commit fences the exact
    # board observations, rather than redoing system or mount probes under locks.
    with kbw._scratch_board_observations(conn, request.task_id, path) as (boards, reads):
        reserve = admission._require_internal(external_canary=request.canary_task_id is not None)
        if request.canary_task_id is not None:
            with policy.open_root(allow_missing=True) as root_fd:
                if root_fd is not None:
                    policy.expected_entry(root_fd, request.task_id, None)
                kbw._require_capacity(policy.base, policy.min_free + reserve, "external_capacity_low",
                                      str(policy.mount), offload_lease=lease)
        may_spawn, _ = kbd._tick_spawn_budget(conn, kbd.DispatchResult(), board=request.board, **caps)
        if not may_spawn:
            return None
        if owner is not None:
            _verify_retained_entry(request, policy, identity)
            _require_retained_idle(conn, request, owner, check_sharing=True)
        if set(kbw._sibling_board_db_files(conn)) != set(boards):
            return None
        with kbc._dispatch_tick_lock(Path(request.database)) as held:
            if not held:
                return None
            with kbw._disk_admission_lock(), kbw._scratch_claim_fence(
                conn, boards, reads, rescan_boards=False,
            ) as unchanged:
                _check_deadline(started)
                if (not unchanged or not _offer_matches(conn, request)
                        or not kb._parents_satisfied(conn, request.task_id)
                        or kbd.check_respawn_guard(conn, request.task_id, lane=request.lane) is not None):
                    return None
                if owner is not None and _retained_owner(conn, request) != owner:
                    return None
                running_profile = conn.execute(
                    "SELECT COUNT(*) FROM tasks WHERE status='running' AND assignee=?", (request.assignee,),
                ).fetchone()[0]
                if cap is not None and running_profile >= cap:
                    return None
                now = int(time.time())
                event = {"source_status": "review"} if request.lane == "review" else None
                run_id = kb._claim_and_open_run(
                    conn, request.task_id, request.lane, lock, now + ttl, now,
                    expect_assignee=request.assignee, event_extra=event,
                )
                if run_id is None:
                    return None
                conn.execute("UPDATE tasks SET worker_pid=?, worker_started_at=? WHERE id=?",
                             (pid, fingerprint, request.task_id))
                conn.execute("UPDATE task_runs SET worker_pid=?, worker_started_at=? WHERE id=?",
                             (pid, fingerprint, run_id))
                kb._append_event(conn, request.task_id, "offload_preparing", {"pid": pid}, run_id=run_id)
                generation = _task_generation(conn, request.task_id)
                return kb.get_task(conn, request.task_id), policy.min_free + reserve, generation


def _verify_retained_entry(
    request: OffloadInspection, policy: _ExternalWorkspace, identity: os.stat_result,
) -> None:
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold

    with policy.open_root() as root_fd:
        entry = policy.expected_entry(root_fd, request.task_id, request.ownership)
        if entry is None or not os.path.samestat(identity, entry):
            raise DiskAdmissionHold("workspace_changed", "retained scratch mount or directory changed")


def _prepare_and_enter(
    conn, task: Task, request: OffloadInspection, policy: _ExternalWorkspace, required_bytes: int,
    started: float, lease: int, identity: os.stat_result | None,
    owner: _RetainedOwner | None, generation: int,
) -> tuple[str, os.stat_result]:
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold, _EXTERNAL_ALLOCATION, _require_capacity

    _check_deadline(started)
    _require_current_claim(conn, task, generation=generation)
    _authorize_canary(conn, request, policy)

    def authorize():
        _authorize_canary(conn, request, policy)

    with policy.open_root(create=owner is None, authorize=authorize) as root_fd:
        _require_capacity(policy.base, required_bytes, "external_capacity_low", str(policy.mount), offload_lease=lease)
        item = policy.expected_entry(root_fd, task.id, request.ownership)
        _check_deadline(started)
        _require_current_claim(conn, task, generation=generation)
        if owner is not None:
            if item is None or not os.path.samestat(identity, item):
                raise DiskAdmissionHold("workspace_changed", "retained scratch device changed")
            _require_retained_idle(conn, request, owner, run_id=task.current_run_id)
            path = request.workspace_path
        else:
            # Any interrupted mkdir is deliberately held without a matching receipt.
            authorize()
            os.mkdir(task.id, mode=0o700, dir_fd=root_fd)
            item = policy.entry(root_fd, task.id)
            if item is None:
                raise DiskAdmissionHold("external_unavailable", "created scratch directory disappeared")
            ownership = policy.ownership(task.id, item.st_ino)
            path = ownership["path"]
            with kb.write_txn(conn):
                _require_current_claim(conn, task)
                kb._append_event(conn, task.id, _EXTERNAL_ALLOCATION, ownership, run_id=task.current_run_id)
                conn.execute("UPDATE tasks SET workspace_path=? WHERE id=?", (path, task.id))
                task.workspace_path = path
        _check_deadline(started)
        fd = os.open(task.id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        try:
            if not os.path.samestat(item, os.fstat(fd)):
                raise DiskAdmissionHold("workspace_changed", "allocated scratch directory was replaced")
            os.fchdir(fd)
        finally:
            os.close(fd)
    return path, item


def _finish_preparation(
    conn, task: Task, lane: str, code: str, *, failure: Exception, workspace_kind: str = "scratch",
) -> bool:
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold
    from hermes_cli.kanban_retry_policy import retry_metadata, spawn_failure_bucket

    storage_hold = isinstance(failure, DiskAdmissionHold)
    bucket = None if storage_hold else spawn_failure_bucket(failure)
    with kb.write_txn(conn):
        if not _claim_current(conn, task, workspace_kind=workspace_kind):
            return False
        metadata = {"retry_status": lane}
        if storage_hold:
            metadata["infrastructure"] = True
        elif bucket:
            metadata.update(retry_metadata(conn, task.id, bucket))
        run_id = kb._end_run(conn, task.id, outcome="spawn_failed", error=code, metadata=metadata)
        conn.execute(
            "UPDATE tasks SET status=?, claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "worker_started_at=NULL, last_heartbeat_at=NULL WHERE id=?", (lane, task.id),
        )
        kind = "offload_prepare_failed" if workspace_kind == "scratch" else f"{workspace_kind}_prepare_failed"
        kb._append_event(conn, task.id, kind, {"code": code}, run_id=run_id)
        return True


def _exec_worker(cmd: list[str], env: dict[str, str], log) -> None:
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.execvpe(cmd[0], cmd, env)


def _preflight_launch(request: OffloadInspection, policy: _ExternalWorkspace) -> bool:
    from gateway.kanban_watchers_common import _kanban_dispatch_allowed
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_workspace as kbw

    if kb.kanban_db_path(board=request.board) != Path(request.database) or not _kanban_dispatch_allowed():
        return False
    caps, _ = _current_limits(request.launch)
    if caps["max_spawn"] is not None and caps["max_spawn"] <= 0:
        return False
    with kbc.connect_closing(Path(request.database)) as conn:
        admission = kbw.DiskAdmission(conn, request.board, dry_run=False)
        if not _current_scratch_policy(admission, request, policy):
            return False
        # A temporary internal floor must stop a new helper before it opens
        # MacOffload. The shared locks are unnecessary for this observation.
        admission._require_internal(external_canary=request.canary_task_id is not None)
    return True


def _launch_external(
    request: OffloadInspection, policy: _ExternalWorkspace, started: float, lease: int,
    owner: _RetainedOwner | None, identity: os.stat_result | None,
) -> str:
    from gateway.kanban_watchers_common import _kanban_dispatch_allowed
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_dispatch as kbd
    from hermes_cli import kanban_db_workspace as kbw

    if kb.kanban_db_path(board=request.board) != Path(request.database):
        return "superseded"
    with kbc.connect_closing(Path(request.database)) as conn:
        claimed = _claim_external(conn, request, policy, started, lease, owner, identity)
        if claimed is None:
            return "superseded"
        task, required_bytes, generation = claimed
        try:
            workspace, entered = _prepare_and_enter(
                conn, task, request, policy, required_bytes, started, lease, identity, owner, generation,
            )
            if owner is not None:
                _require_current_claim(conn, task, generation=generation)
            if request.lane == "review":
                task.skills = list(dict.fromkeys([*(task.skills or []), "sdlc-review"]))
            cmd, env = kbd._worker_launch_command(task, workspace, board=request.board, workspace_root=policy.root)
            with kbd._open_worker_log(task, request.board) as log:
                if owner is not None:
                    kbw._require_external_no_file_holders(
                        workspace, code="external_owner_held", except_pid=os.getpid(), offload_lease=lease,
                    )
                observation = (kbw._scratch_board_observations(conn, task.id, Path(workspace))
                               if owner is not None else nullcontext(([], [])))
                with observation as (boards, reads):
                    if owner is not None:
                        _verify_retained_entry(request, policy, entered)
                        _require_retained_idle(conn, request, owner, run_id=task.current_run_id, check_sharing=True)
                        if set(kbw._sibling_board_db_files(conn)) != set(boards):
                            raise kbw.DiskAdmissionHold("workspace_changed", "retained workspace board set changed")
                    if (not os.path.samestat(entered, os.stat(".", follow_symlinks=False))
                            or not os.path.samestat(entered, os.stat(workspace, follow_symlinks=False))):
                        raise kbw.DiskAdmissionHold("workspace_changed", "scratch mount changed before worker exec")
                    _check_deadline(started)
                    if not _kanban_dispatch_allowed() or (request.lane == "review" and not kbd.review_dispatch_enabled()):
                        raise kbw.DiskAdmissionHold("dispatch_paused", "dispatch paused before the worker handoff")
                    if owner is not None:
                        admission = kbw.DiskAdmission(conn, request.board, dry_run=False)
                        if not _current_scratch_policy(admission, request, policy):
                            raise kbw.DiskAdmissionHold("external_dispatch_held", "external policy changed before handoff")
                    _authorize_canary(conn, request, policy)
                    with kbw._scratch_claim_fence(conn, boards, reads, rescan_boards=False) as unchanged:
                        if not _claim_current(conn, task):
                            return "superseded"
                        if owner is not None:
                            _require_current_claim(conn, task, generation=generation)
                            if not unchanged or _retained_owner(conn, request, run_id=task.current_run_id) != owner:
                                raise kbw.DiskAdmissionHold("workspace_changed", "retained owner changed before handoff")
                        fingerprint = conn.execute("SELECT worker_started_at FROM tasks WHERE id=?",
                                                   (task.id,)).fetchone()[0]
                        # Existing managed recovery joins the durable launcher evidence on this event.
                        kb._append_event(conn, task.id, "spawned", {
                            "pid": os.getpid(), "started_at": fingerprint, "phase": "offload_handoff",
                        }, run_id=task.current_run_id)
                        generation = _task_generation(conn, task.id)
                    _write_receipt(request, "handoff", started)
                    if owner is not None:
                        # Existing SQLite readers cannot see a board created while handing off.
                        try:
                            current_boards = set(kbw._sibling_board_db_files(conn))
                        except OSError as exc:
                            raise kbw.DiskAdmissionHold(
                                "workspace_changed", "cannot verify retained workspace boards before exec",
                            ) from exc
                        if current_boards != set(boards):
                            raise kbw.DiskAdmissionHold(
                                "workspace_changed", "retained workspace board set changed before exec",
                            )
                    _check_deadline(started)
                    if not _claim_current(conn, task):
                        return "superseded"
                    if owner is not None:
                        _require_current_claim(conn, task, generation=generation)
                        if (not kbw._scratch_observations_unchanged(reads)
                                or _retained_owner(conn, request, run_id=task.current_run_id, spawned_event=generation) != owner):
                            raise kbw.DiskAdmissionHold("workspace_changed", "retained owner changed before exec")
                    row = conn.execute("SELECT claim_expires FROM tasks WHERE id=?", (task.id,)).fetchone()
                    if row is None or row[0] is None or row[0] <= int(time.time()):
                        raise kbw.DiskAdmissionHold("workspace_changed", "offload claim expired before worker exec")
                    # exec preserves the registered PID and kernel birth stamp. The
                    # non-inheritable offload descriptor is released by successful exec.
                    _exec_worker(cmd, env, log)
            return "handoff"
        except kbw.DiskAdmissionHold as exc:
            _finish_preparation(conn, task, request.lane, exc.code, failure=exc)
            raise
        except Exception as exc:
            _finish_preparation(conn, task, request.lane, "offload_bootstrap_failed", failure=exc)
            return "failed"


def _inspect(request: OffloadInspection, lease: int, started: float) -> None:
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.kanban_db_workspace import DiskAdmissionHold, _ExternalWorkspace, _require_capacity

    lock = Path(request.directory) / _LEASE_NAME
    if not os.path.samestat(os.stat(lock, follow_symlinks=False), os.fstat(lease)):
        return
    import fcntl

    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(lease, False)
    policy = _ExternalWorkspace(Path(request.mount), Path(request.volume_directory),
                                request.volume_id, request.min_free, request.board)
    state, code = "verified", None
    try:
        if time.monotonic() - started >= _PROBE_LIMIT_SECONDS:
            state = "overdue"
        elif not _current_offer(request):
            state = "superseded"
        elif request.launch is not None and not _preflight_launch(request, policy):
            state = "superseded"
        else:
            owner = None
            identity = None
            if request.launch is not None and request.ownership is not None:
                with kbc.connect_closing(Path(request.database)) as conn:
                    owner = _retained_owner(conn, request)
                    _require_retained_idle(conn, request, owner)
            with policy.open_root(allow_missing=request.ownership is None) as root_fd:
                if root_fd is not None:
                    identity = policy.expected_entry(root_fd, request.task_id, request.ownership)
                _require_capacity(
                    policy.base, policy.min_free, "external_capacity_low", str(policy.mount), offload_lease=lease,
                )
            if time.monotonic() - started >= _PROBE_LIMIT_SECONDS:
                state = "overdue"
            elif not _current_offer(request):
                state = "superseded"
            elif request.launch is not None:
                state = _launch_external(request, policy, started, lease, owner, identity)
    except DiskAdmissionHold as exc:
        state, code = "held", exc.code
    except (OSError, sqlite3.Error):
        state, code = "failed", "inspection_unavailable"
    _write_receipt(request, state, started, code=code)


if __name__ == "__main__":
    import hermes_bootstrap

    _inspect(OffloadInspection(**json.load(sys.stdin)), int(sys.argv[1]), float(sys.argv[2]))
