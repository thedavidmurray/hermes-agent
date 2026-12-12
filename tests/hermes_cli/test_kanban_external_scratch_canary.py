"""A board scratch canary scopes new placements without retiring existing ownership."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import time

import pytest

from gateway import kanban_watchers_common
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_workspace as kbw
from hermes_cli import kanban_offload as offload


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    home = root / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: root)
    for key in ("HERMES_HOME", "HERMES_KANBAN_HOME"):
        monkeypatch.setenv(key, str(home))
    for key in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_WORKSPACES_ROOT"):
        monkeypatch.delenv(key, raising=False)
    (home / "config.yaml").write_text(
        "kanban:\n  disk_guard:\n    enabled: true\n    min_free_gb: 40\n    per_job_gb: 8\n"
    )
    mount = root / "fixture-mount"
    base = mount / "scratch"
    base.mkdir(parents=True)
    marker = mount / ".hermes-kanban-volume"
    marker.write_text("fixture-volume")
    # Use actual directory descriptors and SQLite on this host. Only the
    # mount fact and capacity are synthetic; the test never touches MacOffload.
    monkeypatch.setattr(Path, "is_mount", lambda path: path == mount)
    free = {"internal": 48, "external": 116}
    monkeypatch.setattr(kbw, "_available_bytes", lambda path, **_: 10**9 * (
        free["external"] if path == base else free["internal"]
    ))
    kb.create_board("pilot")
    kb.create_board("sibling")
    metadata_path = kb.board_metadata_path("pilot")

    def configure(**overrides):
        metadata = kb.read_board_metadata("pilot")
        metadata["external_scratch"] = dict(
            mount=str(mount), directory="scratch", volume_id="fixture-volume", **overrides,
        )
        metadata_path.write_text(json.dumps(metadata))

    return configure, mount, marker, free


def _task(conn, monkeypatch, task_id, board, kind="scratch", path=None):
    with monkeypatch.context() as patch:
        patch.setattr(kb, "_new_task_id", lambda: task_id)
        kb.create_task(conn, title=task_id, assignee="default", board=board,
                       workspace_kind=kind, workspace_path=str(path) if path else None)
    return kb.get_task(conn, task_id)


def test_exact_board_canary_preview_splits_capacity_without_touching_peers(pilot, tmp_path, monkeypatch):
    configure, mount, _, free = pilot
    workspace = mount / "scratch" / "pilot" / "workspaces"
    repo = tmp_path / "local-repo"
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    with kbc.connect_closing(board="pilot") as writer, kbc.connect_closing(board="sibling") as sibling:
        canary = _task(writer, monkeypatch, "t_00001111", "pilot")
        peer = _task(writer, monkeypatch, "t_00002222", "pilot")
        worktree = _task(writer, monkeypatch, "t_00003333", "pilot", "worktree", repo)
        direct = _task(writer, monkeypatch, "t_00004444", "pilot", "dir", tmp_path)
        duplicate = _task(sibling, monkeypatch, canary.id, "sibling")
        assert kb.claim_task(sibling, duplicate.id)
        configure(canary_task_id=canary.id)
        with closing(sqlite3.connect(kb.kanban_db_path("pilot").as_uri() + "?mode=ro", uri=True)) as reader:
            reader.row_factory = sqlite3.Row
            admission = kbw.DiskAdmission(reader, "pilot", dry_run=True)
            with pytest.raises(kbw.DiskAdmissionHold, match="56.0 GB required"):
                with admission.admit(peer, preview=True):
                    pytest.fail("local reservation must not shrink for a peer")
            with admission.admit(canary, preview=True) as selected:
                assert selected.worker_root == workspace
                assert selected.external_reserve == 116 * 10**9
            assert reader.total_changes == 0
        assert not workspace.exists()
        free["internal"] = 90
        policy = kbw.DiskAdmission(writer, "pilot", dry_run=True)
        for task in (peer, worktree, direct):
            with policy.admit(task, preview=True) as placement:
                assert placement.external is None
        assert offload.offer(policy, peer, "ready") is None
        sibling_policy = kbw.DiskAdmission(sibling, "sibling", dry_run=True)
        with sibling_policy.admit(duplicate, preview=True) as identical_id:
            assert identical_id.external is None
        assert offload.offer(sibling_policy, duplicate, "ready") is None


@pytest.mark.platforms("macos")
def test_native_canary_helper_checks_capacity_mount_and_changed_selector(pilot, monkeypatch):
    configure, mount, marker, free = pilot
    monkeypatch.setattr(kanban_watchers_common, "_kanban_dispatch_allowed", lambda: True)
    root = mount / "scratch" / "pilot" / "workspaces"
    with kbc.connect_closing(board="pilot") as conn:
        task = _task(conn, monkeypatch, "t_ffff0001", "pilot")
        peer = _task(conn, monkeypatch, "t_ffff0002", "pilot")
        assert kb.claim_task(conn, peer.id)
        configure(canary_task_id=task.id)
        d = kbw.DiskAdmission(conn, "pilot", dry_run=True, automatic=True)
        with pytest.raises(kbw.DiskAdmissionHold, match="automatic external"):
            with d.admit(task, preview=True):
                pytest.fail("the ordinary dispatcher must defer without entering the mount")
        request = offload.for_launch(offload.offer(d, task, "ready"), max_spawn=10, max_in_progress=10,
                                    per_profile_cap=10, ttl_seconds=None)
        assert request.launch is not None
        assert offload._preflight_launch(request, d.canary_policy)
        free["internal"] = 47
        with pytest.raises(kbw.DiskAdmissionHold, match="48.0 GB required"):
            offload._preflight_launch(request, d.canary_policy)
        free["internal"] = 48
        free["external"] = 115
        with pytest.raises(kbw.DiskAdmissionHold, match="116.0 GB required"):
            offload._claim_external(conn, request, d.canary_policy, time.monotonic(), -1, None, None)
        assert kb.get_task(conn, task.id).status == "ready"
        free["external"] = 116
        marker.write_text("wrong-device")
        with pytest.raises(kbw.DiskAdmissionHold, match="identity marker"):
            offload._claim_external(conn, request, d.canary_policy, time.monotonic(), -1, None, None)
        marker.write_text("fixture-volume")
        configure(canary_task_id=peer.id)
        assert not offload._preflight_launch(request, d.canary_policy)
        assert offload._claim_external(conn, request, d.canary_policy, time.monotonic(), -1, None, None) is None
        assert not root.exists()
        configure(canary_task_id=task.id)
        started = time.monotonic()
        launched, reserve, generation = offload._claim_external(
            conn, request, d.canary_policy, started, -1, None, None,
        )
        assert reserve == 116 * 10**9
        configure(canary_task_id=peer.id)
        with pytest.raises(kbw.DiskAdmissionHold, match="selection changed"):
            offload._prepare_and_enter(
                conn, launched, request, d.canary_policy, reserve, started, -1, None, None, generation,
            )
        assert not root.exists()
        configure(canary_task_id=task.id)
        fd = kbw.os.open(".", kbw.os.O_RDONLY)
        try:
            workdir, _ = offload._prepare_and_enter(
                conn, launched, request, d.canary_policy, reserve, started, -1, None, None, generation,
            )
        finally:
            kbw.os.fchdir(fd)
            kbw.os.close(fd)
        assert Path(workdir) == root / task.id
        state = kb.get_task(conn, task.id)
        assert state.status == "running" and state.workspace_path == str(root / task.id)
        recorded = kbw._external_allocation(conn, task.id, state.workspace_path)
        assert recorded["inode"] == (root / task.id).stat().st_ino
        configure(canary_task_id=peer.id)
        retained = kbw.DiskAdmission(conn, "pilot", dry_run=True)
        free["internal"] = 90
        free["external"] = 130
        with retained.admit(state, preview=True) as placement:
            assert placement.ownership == recorded
            assert placement.worker_root == root
        retained_offer = offload.offer(retained, state, "ready")
        assert retained_offer.ownership == recorded and retained_offer.canary_task_id is None


def test_invalid_canary_policy_cannot_select_an_external_target(pilot, monkeypatch):
    configure, mount, _, _ = pilot
    with kbc.connect_closing(board="pilot") as conn:
        task = _task(conn, monkeypatch, "t_00009999", "pilot")
        configure(canary_task_id=[task.id])
        invalid = kbw.DiskAdmission(conn, "pilot", dry_run=True)
        with pytest.raises(kbw.DiskAdmissionHold, match="one exact task ID"):
            with invalid.admit(task, preview=True):
                pytest.fail("malformed opt-in cannot dispatch")
        assert offload.offer(invalid, task, "ready") is None
        assert not (mount / "scratch" / "pilot").exists()


@pytest.mark.platforms("macos")
def test_dispatch_offers_launch_for_only_board_canary(pilot, monkeypatch, all_assignees_spawnable):
    from hermes_cli import kanban_db_dispatch as kbd

    configure, mount, _, _ = pilot
    observed = []

    def inspect_without_starting(request):
        observed.append(request)
        return "fixture-captured"

    monkeypatch.setattr(offload, "inspect_next", inspect_without_starting)
    monkeypatch.setattr(kbd, "_default_spawn", lambda *a, **kw: pytest.fail("unexpected worker launch"))
    opts = {"max_spawn": 3, "max_in_progress": 4, "max_in_progress_per_profile": 2,
            "ttl_seconds": 83}
    with kbc.connect_closing(board="pilot") as writer, kbc.connect_closing(board="sibling") as sibling:
        canary = _task(writer, monkeypatch, "t_00000111", "pilot")
        peer = _task(writer, monkeypatch, "t_00000222", "pilot")
        duplicate = _task(sibling, monkeypatch, canary.id, "sibling")
        busy = _task(sibling, monkeypatch, "t_00000333", "sibling")
        assert kb.claim_task(sibling, busy.id)
        configure(canary_task_id=canary.id)

        blocked = kbd.dispatch_once(writer, board="pilot", **{**opts, "max_in_progress": 1})
        assert not blocked.spawned and not observed
        normal = kbd.dispatch_once(writer, board="pilot", **opts)
        assert not normal.spawned and normal.offload_inspection == "fixture-captured"
        assert len(observed) == 1
        request = observed[0]
        assert (request.board, request.task_id, request.canary_task_id, request.lane) == (
            "pilot", canary.id, canary.id, "ready",
        )
        assert request.launch == {"max_spawn": 3, "max_in_progress": 4,
                                  "per_profile_cap": 2, "ttl_seconds": 83}
        assert (peer.id, "data_capacity_low") in normal.disk_admission_held
        assert kb.get_task(writer, canary.id).status == "ready"
        assert kb.get_task(writer, peer.id).workspace_path is None

        sibling_result = kbd.dispatch_once(sibling, board="sibling", **opts)
        assert not sibling_result.spawned and sibling_result.offload_inspection is None
        assert len(observed) == 1 and kb.get_task(sibling, duplicate.id).status == "ready"
        assert not (mount / "scratch" / "pilot").exists()


@pytest.mark.platforms("macos")
def test_failed_reserved_review_cannot_hand_its_disk_slot_to_canary(
    pilot, monkeypatch, all_assignees_spawnable,
):
    from hermes_cli import kanban_db_dispatch as kbd

    configure, mount, _, _ = pilot
    observed = []
    launches = []

    def inspect_without_starting(request):
        observed.append(request)
        return "fixture-captured"

    def failed_worker(task, *_args, **_kwargs):
        launches.append(task.id)
        raise RuntimeError("disposable launch failure")

    monkeypatch.setattr(offload, "inspect_next", inspect_without_starting)
    monkeypatch.setattr(kbd, "_default_spawn", failed_worker)
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: True)
    with kbc.connect_closing(board="pilot") as writer:
        canary = _task(writer, monkeypatch, "t_00000111", "pilot")
        review = _task(writer, monkeypatch, "t_00000222", "pilot")
        assert kb.request_review(writer, review.id)
        configure(canary_task_id=canary.id)

        failed = kbd.dispatch_once(writer, board="pilot", max_in_progress=3)
        assert not failed.spawned and launches == [review.id]
        assert len(observed) == 1 and observed[0].task_id == canary.id
        assert observed[0].launch is None
        assert kb.get_task(writer, canary.id).current_run_id is None

        assert kb.get_task(writer, review.id).current_run_id is None
        assert kb.archive_task(writer, review.id)
        kbd.dispatch_once(writer, board="pilot", max_in_progress=3)
        assert len(observed) == 2 and observed[1].task_id == canary.id
        assert observed[1].launch is not None
        assert launches == [review.id]
        assert not (mount / "scratch" / "pilot").exists()
