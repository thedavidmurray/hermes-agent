"""Prepare and hand off macOS Git worktrees outside dispatcher critical sections."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import stat
import subprocess
import time

from hermes_cli import kanban_db_workspace as kbw, kanban_dir_prepare as supervised, kanban_offload


@dataclass(frozen=True)
class Plan:
    requested: Path
    resolved_request: Path
    target: Path
    repo: Path
    common_dir: Path
    common_identity: os.stat_result
    repo_identity: os.stat_result
    branch: str
    head: str
    branch_head: str | None
    retained: bool
    device: int
    policy: kbw._ExternalWorkspace | None = None
    allocation: dict | None = None


def _same(a: Path | None, b: Path) -> bool:
    return kbw._path_key(a) == kbw._path_key(b)


def _expected_branch(task) -> str:
    return (task.branch_name or "").strip() or f"wt/{task.id}"


def _validate_checkout(plan: Plan) -> None:
    admin = kbw._git_abs_path(plan.target, "--absolute-git-dir")
    visible = plan.target / ".git"
    if (admin is None or not _same(admin.parent, plan.common_dir / "worktrees")
            or not stat.S_ISREG(visible.lstat().st_mode)
            or not _same(kbw._git_toplevel(plan.target), plan.target)
            or not _same(kbw._git_common_dir(plan.target), plan.common_dir)
            or kbw._git_current_branch(plan.target) != plan.branch):
        raise kbw.DiskAdmissionHold("worktree_branch_held", "worktree registration or branch does not match")
    # A copied gitfile can borrow a different checkout's administrative
    # directory and branch. Verify the registration's own backlink too.
    fd = os.open(admin / "gitdir", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as backlink:
        metadata = os.fstat(backlink.fileno())
        data = backlink.read(16_385) if stat.S_ISREG(metadata.st_mode) else b""
    target = admin / os.fsdecode(data.rstrip(b"\r\n"))
    if (metadata.st_dev != plan.common_identity.st_dev or not data or len(data) > 16_384
            or not _same(target.resolve(), visible)):
        raise kbw.DiskAdmissionHold("worktree_branch_held", "worktree registration belongs to a different checkout")


def _local_repo(path: Path, local_device: int) -> tuple[Path, os.stat_result]:
    identity = path.lstat()
    if identity.st_dev != local_device or not path.is_dir():
        raise kbw.DiskAdmissionHold("worktree_admin_held", "Git repository and admin directory must be local")
    return path, identity


def _plan(conn, candidate: supervised.Offer, root: Path) -> Plan:
    from hermes_cli import kanban_db as kb

    task = kb.get_task(conn, candidate.task_id)
    admission = kbw.DiskAdmission(conn, candidate.board, dry_run=False)
    policy = admission.external
    if task is None or not supervised._live_pilot(conn, candidate) or policy is None:
        raise kbw.DiskAdmissionHold("worktree_plan_changed", "worktree offer no longer matches its policy")

    local_device = root.stat().st_dev
    branch = _expected_branch(task)
    allocation = kbw._external_allocation(conn, task.id, task.workspace_path) if task.workspace_path else None
    requested = candidate.workspace_path or (candidate.anchor or "").strip()
    if not requested:
        raise kbw.DiskAdmissionHold("worktree_path_invalid", "worktree requires a repository or board default")
    requested_path = Path(requested).expanduser()
    path = requested_path.resolve()
    policy_target = policy.root / task.id
    if allocation is not None:
        if (path != policy_target or task.workspace_path != str(policy_target)
                or allocation != policy.ownership(task.id, allocation.get("inode"))):
            raise kbw.DiskAdmissionHold("worktree_external_held", "external worktree allocation does not match")
        with policy.open_root() as fd:
            policy.expected_entry(fd, task.id, allocation)
        repo = path
        target = path
        retained = True
    else:
        if path.is_relative_to(policy.mount) or kbw._nearest_existing_path(path).stat().st_dev != local_device:
            raise kbw.DiskAdmissionHold("worktree_external_held", "unowned external worktree or repository")
        native = kbw._plan_worktree_workspace(task, candidate.board)
        if native.branch != branch:
            raise kbw.DiskAdmissionHold("worktree_branch_held", "worktree planner cannot reuse a foreign branch")
        target = native.path.resolve()
        if target.is_relative_to(policy.mount) or kbw._nearest_existing_path(target).stat().st_dev != local_device:
            raise kbw.DiskAdmissionHold("worktree_external_held", "unowned external worktree target")
        retained = target.exists()
        repo = target if retained else native.repository
        if repo is None:
            raise kbw.DiskAdmissionHold("worktree_plan_changed", "worktree source registration is missing")
        repo = repo.resolve()
        if native.automatic and not retained:
            target = policy_target
        else:
            policy = None

    common = kbw._git_common_dir(repo)
    if common is None:
        raise kbw.DiskAdmissionHold("worktree_admin_held", "Git common directory is unreadable")
    common, common_identity = _local_repo(common, local_device)
    # A retained external checkout reads its local common directory, but does
    # not require the checkout itself to reside on the Data volume.
    repo_identity = repo.lstat()
    if not retained:
        _, repo_identity = _local_repo(repo, local_device)

    if branch.startswith("-") or kbw._git(repo, "check-ref-format", f"refs/heads/{branch}", timeout=5).returncode:
        raise kbw.DiskAdmissionHold("worktree_branch_held", "invalid worktree branch")
    head = kb._git_out(repo, "rev-parse", "--verify", "HEAD")
    branch_head = kb._git_out(repo, "rev-parse", "--verify", f"refs/heads/{branch}")
    if head is None or (retained and branch_head != head):
        raise kbw.DiskAdmissionHold("worktree_branch_held", "worktree HEAD does not match its intended branch")

    reserve = admission._require_internal()
    device = local_device
    if policy is not None:
        with policy.open_root(allow_missing=allocation is None) as fd:
            if fd is not None:
                policy.expected_entry(fd, task.id, allocation)
            device = policy.base.lstat().st_dev
            kbw._require_capacity(policy.base, policy.min_free + reserve, "external_capacity_low", str(policy.mount))
    plan = Plan(requested_path, path, target, repo, common, common_identity, repo_identity,
                branch, head, branch_head, retained, device, policy, allocation)
    if retained:
        _validate_checkout(plan)
        previous = kb._latest_event(conn, task.id, "worktree_prepared")
        payload = kb._json_dict(previous["payload"]) if previous else {}
        admin = payload.get("common_dir")
        if payload.get("path") == str(target) and admin is not None and admin != str(common):
            raise kbw.DiskAdmissionHold("worktree_admin_held", "worktree Git common directory changed")
    return plan


@contextmanager
def _git_lease(plan: Plan, root: Path):
    common = plan.common_identity
    fd = supervised._lease(root, f".worktree-git-{common.st_dev}-{common.st_ino}.lock")
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise kbw.DiskAdmissionHold("worktree_admin_busy", "another preparation is using Git metadata") from exc
        lease = os.fstat(fd)
        yield fd, [common.st_dev, common.st_ino, lease.st_dev, lease.st_ino]
    finally:
        # Do not explicitly unlock this open file description. An inherited
        # descriptor keeps the lease held until the actual Git child exits.
        os.close(fd)


def _ensure_parent(directory: supervised.Directory, authorize) -> None:
    if not directory.missing:
        raise kbw.DiskAdmissionHold("worktree_path_held", "target appeared before worktree creation")
    fd = directory.fd
    with ExitStack() as handles:
        for name in directory.missing[:-1]:
            authorize()
            try:
                os.mkdir(name, dir_fd=fd)
            except FileExistsError:
                pass
            fd = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=fd)
            handles.callback(os.close, fd)
            if os.fstat(fd).st_dev != directory.ancestor.st_dev:
                raise kbw.DiskAdmissionHold("worktree_path_held", "worktree parent crossed filesystem")
        if not os.path.samestat(directory.path.parent.lstat(), os.fstat(fd)) or directory.path.exists():
            raise kbw.DiskAdmissionHold("worktree_path_held", "worktree target or parent changed before creation")


def _materialize(plan: Plan, env: dict, git_lease: int, slot_lease: int, timeout: float) -> None:
    # The hardened environment preserves the existing guarantees around hooks,
    # filesystem monitors and filters. Git runs only after the claim check.
    args = ["git", "-C", str(plan.repo), "-c", "checkout.workers=1", "worktree", "add"]
    if plan.branch_head is None:
        args.extend(["-b", plan.branch, str(plan.target), plan.head])
    else:
        args.extend([str(plan.target), plan.branch])
    result = subprocess.run(
        args, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
        pass_fds=(git_lease, slot_lease), check=False,
    )
    if result.returncode:
        raise kbw.DiskAdmissionHold("worktree_git_failed", "Git worktree add did not settle cleanly")


def _prepare(conn, candidate, task, plan, root, directory, started, slot_lease, generation, authorize):
    from hermes_cli import kanban_db as kb
    from hermes_cli._subprocess_compat import noninteractive_repo_git_env

    if plan.retained:
        _validate_checkout(plan)
        return generation
    with _git_lease(plan, root) as (lease, identity):
        env = noninteractive_repo_git_env(plan.repo)
        if env is None:
            raise kbw.DiskAdmissionHold("worktree_git_failed", "Git checkout configuration cannot be verified")
        if (not os.path.samestat(plan.common_dir.lstat(), plan.common_identity)
                or not os.path.samestat(plan.repo.lstat(), plan.repo_identity)
                or not _same(kbw._git_toplevel(plan.repo), plan.repo)
                or not _same(kbw._git_common_dir(plan.repo), plan.common_dir)
                or kb._git_out(plan.repo, "rev-parse", "--verify", "HEAD") != plan.head
                or kb._git_out(plan.repo, "rev-parse", "--verify", f"refs/heads/{plan.branch}") != plan.branch_head):
            raise kbw.DiskAdmissionHold("worktree_plan_changed", "Git repository or branch changed before preparation")
        admission = kbw.DiskAdmission(conn, candidate.board, dry_run=False)
        reserve = admission._require_internal()
        if not supervised._within_handoff_capacity(conn, candidate):
            raise kbw.DiskAdmissionHold("worktree_dispatch_capacity", "worktree preparation capacity changed")
        authorize()
        with kb.write_txn(conn):
            kanban_offload._require_current_claim(conn, task, generation=generation,
                                                 workspace_kind="worktree")
            kb._append_event(conn, task.id, "worktree_git_mutation", {
                "git_lease": identity, "claim_lock": task.claim_lock, "path": str(plan.target),
            }, run_id=task.current_run_id)

        # The materialization event is part of the exact claim generation.
        generation = kanban_offload._task_generation(conn, task.id)

        def authorize_git():
            authorize(generation)

        if plan.policy is not None:
            with plan.policy.open_root(create=True, authorize=authorize_git) as fd:
                plan.policy.expected_entry(fd, task.id, None)
                kbw._require_capacity(plan.policy.base, plan.policy.min_free + reserve,
                                      "external_capacity_low", str(plan.policy.mount))
        _ensure_parent(directory, authorize_git)
        authorize_git()
        timeout = started + supervised._PREP_TIMEOUT - time.monotonic()
        if timeout <= 0:
            raise kbw.DiskAdmissionHold("worktree_preparation_overdue", "worktree creation deadline passed")
        _materialize(plan, env, lease, slot_lease, timeout)
        # Record proven materialization even if the later launch policy stops
        # the worker. No further Git or filesystem writes are authorized here.
        supervised._check_time(started)
        kanban_offload._require_current_claim(conn, task, generation=generation, workspace_kind="worktree")
        _validate_checkout(plan)
    return generation


def _record_placement(conn, task, plan: Plan, identity: os.stat_result, generation: int, started: float) -> int:
    from hermes_cli import kanban_db as kb

    volume = plan.policy
    allocation = plan.allocation
    if volume is not None:
        with volume.open_root() as fd:
            current = volume.entry(fd, task.id)
            if (current is None or not os.path.samestat(current, identity)
                    or (allocation is not None and allocation != volume.ownership(task.id, current.st_ino))):
                raise kbw.DiskAdmissionHold("worktree_external_held", "prepared worktree identity changed")
            allocation = volume.ownership(task.id, current.st_ino)
    with kb.write_txn(conn):
        supervised._check_time(started)
        kanban_offload._require_current_claim(conn, task, generation=generation, workspace_kind="worktree")
        if allocation is not None and plan.allocation is None:
            kb._append_event(conn, task.id, kbw._EXTERNAL_ALLOCATION, allocation, run_id=task.current_run_id)
        conn.execute("UPDATE tasks SET workspace_path=?, branch_name=? WHERE id=?",
                     (str(plan.target), plan.branch, task.id))
        kb._append_event(conn, task.id, "worktree_prepared", {
            "path": str(plan.target), "branch": plan.branch,
            "device": identity.st_dev, "inode": identity.st_ino,
            "common_dir": str(plan.common_dir),
        }, run_id=task.current_run_id)
        updated_generation = kanban_offload._task_generation(conn, task.id)
    task.workspace_path, task.branch_name = str(plan.target), plan.branch
    return updated_generation


def launch(conn, candidate: supervised.Offer, root: Path, started: float, slot: int, lease: int) -> str:
    """Use the native claim and exec handoff after isolated Git preparation."""
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as kbd

    plan = _plan(conn, candidate, root)
    with supervised._open_directory(plan.target, plan.device) as directory:
        claimed = supervised._claim(conn, candidate, directory, root, started)
        if claimed is None:
            return "superseded"
        task, fingerprint, generation = claimed
        try:
            def authorize(expected=None):
                supervised._check_time(started)
                if (plan.requested.resolve() != plan.resolved_request
                        or not os.path.samestat(plan.common_dir.lstat(), plan.common_identity)
                        or not os.path.samestat(plan.repo.lstat(), plan.repo_identity)):
                    raise kbw.DiskAdmissionHold("worktree_plan_changed", "worktree path or Git identity changed")
                if not supervised._may_dispatch(candidate) or not supervised._live_pilot(conn, candidate):
                    raise kbw.DiskAdmissionHold("worktree_dispatch_paused", "worktree preparation policy changed")
                supervised._check_time(started)
                kanban_offload._require_current_claim(conn, task, generation=generation if expected is None else expected,
                                                     workspace_kind="worktree")

            generation = _prepare(conn, candidate, task, plan, root, directory, started, lease, generation, authorize)
            _validate_checkout(plan)
            with supervised._open_directory(plan.target, plan.device) as entry:
                if entry.missing:
                    raise kbw.DiskAdmissionHold("worktree_path_held", "prepared worktree is missing")
                if plan.retained:
                    authorize()
                generation = _record_placement(conn, task, plan, entry.ancestor, generation, started)
                identity = supervised._enter(entry, authorize)

            volume = plan.policy
            if candidate.lane == "review":
                task.skills = list(dict.fromkeys([*(task.skills or ()), "sdlc-review"]))
            cmd, env = kbd._worker_launch_command(
                task, str(plan.target), board=candidate.board, workspace_root=volume.root if volume else None,
            )
            with kbd._open_worker_log(task, candidate.board) as log:
                if (not os.path.samestat(plan.target.lstat(), identity)
                        or not os.path.samestat(os.stat("."), identity)
                        or not supervised._within_handoff_capacity(conn, candidate)):
                    raise kbw.DiskAdmissionHold("worktree_plan_changed", "worktree identity or capacity changed")
                authorize()
                with kb.write_txn(conn):
                    kanban_offload._require_current_claim(conn, task, generation=generation,
                                                         workspace_kind="worktree")
                    kb._append_event(conn, task.id, "spawned", {
                        "pid": os.getpid(), "started_at": fingerprint, "phase": "worktree_handoff",
                    }, run_id=task.current_run_id)
                    generation = kanban_offload._task_generation(conn, task.id)
                supervised._write_receipt(root, slot, candidate, started, "handoff")
                kb._fire_worker_spawned_hook(conn, task, str(plan.target), os.getpid(), board=candidate.board)
                with open(os.devnull, "rb") as stdin:
                    os.dup2(stdin.fileno(), 0)
                authorize()
                kanban_offload._exec_worker(cmd, env, log)
            return "handoff"
        except Exception as exc:
            code = exc.code if isinstance(exc, kbw.DiskAdmissionHold) else "worktree_bootstrap_failed"
            if kanban_offload._finish_preparation(
                conn, task, candidate.lane, code, failure=exc, workspace_kind="worktree",
            ):
                supervised._record_hold(conn, candidate, code, settled_run=task.current_run_id)
            return "held"
