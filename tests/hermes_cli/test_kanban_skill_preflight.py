"""Pinned skills are a capability precondition, not a crash/retry experiment."""
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    worker = home / "profiles" / "worker"
    worker.mkdir(parents=True)
    (worker / "config.yaml").write_text("{}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: lambda name: True)
    kb.init_db()
    return home, worker


def skill(root, name, extra=""):
    path = root / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: Test skill\n{extra}---\n# Test\n")
    return path


def test_create_rejects_missing_skill_for_assignee(homes):
    home, _ = homes
    # A skill visible to the creator must not validate a worker's pin.
    skill(home / "skills", "creator-only")
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="worker.*nonexistent-skill-xyz"):
            kb.create_task(conn, title="invalid pin", assignee="worker",
                           skills=["nonexistent-skill-xyz"])
        with pytest.raises(ValueError, match="worker.*creator-only"):
            kb.create_task(conn, title="wrong profile", assignee="worker", skills=["creator-only"])
        assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0


def test_dispatch_blocks_legacy_missing_pin_without_spawning(homes):
    spawns = []
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="legacy pin", assignee="worker")
        # Simulate an old card, a deleted skill, or reassignment after creation.
        conn.execute("UPDATE tasks SET skills=? WHERE id=?",
                     (json.dumps(["nonexistent-skill-xyz"]), task_id))
        conn.commit()
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: spawns.append(a))
        task = kb.get_task(conn, task_id)
        assert task is not None
        assert task.status == "blocked"
        assert task.block_kind == "capability"
        assert not spawns and not result.spawned
        assert task_id in result.auto_blocked
        run = conn.execute("SELECT * FROM task_runs WHERE task_id=?", (task_id,)).fetchone()
        assert run["outcome"] == "blocked"
        assert "worker" in run["summary"] and "nonexistent-skill-xyz" in run["summary"]
        assert not json.loads(run["metadata"] or "{}").get("infrastructure", False)
        assert conn.execute("SELECT count(*) FROM task_runs WHERE outcome='crashed'").fetchone()[0] == 0
        kb.recompute_ready(conn)
        kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: spawns.append(a))
        assert not spawns
        assert conn.execute("SELECT count(*) FROM task_runs WHERE task_id=?", (task_id,)).fetchone()[0] == 1


def test_dispatch_without_pins_keeps_existing_behavior(homes):
    spawns = []
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="no pins", assignee="worker")
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: spawns.append(a))
        assert [row[0] for row in result.spawned] == [task_id]
        assert len(spawns) == 1


def test_external_and_bundled_profile_skills_resolve(homes):
    _, worker = homes
    skill(worker / "skills", "bundled-fixture")
    skill(worker / "external", "external-fixture")
    (worker / "config.yaml").write_text("skills:\n  external_dirs: [external]\n")
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="valid pins", assignee="worker",
                                skills=["bundled-fixture", "external-fixture"])
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: None)
        assert [row[0] for row in result.spawned] == [task_id]


@pytest.mark.parametrize("extra_config", ["disabled: [blocked-fixture]", "platform_disabled: {cli: [blocked-fixture]}"])
def test_disabled_pins_rejected(homes, extra_config):
    _, worker = homes
    skill(worker / "skills", "blocked-fixture")
    (worker / "config.yaml").write_text(f"skills:\n  {extra_config}\n")
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="worker.*blocked-fixture"):
            kb.create_task(conn, title="disabled", assignee="worker", skills=["blocked-fixture"])


def test_plugin_skill_resolves_through_worker_registry(homes, monkeypatch):
    from hermes_cli import plugins
    from hermes_cli.plugins import PluginManager
    from hermes_cli.kanban_skill_preflight import pinned_skill_error
    _, worker = homes
    md = skill(worker / "plugins" / "demo" / "skills", "plugin-fixture")
    manager = PluginManager()
    manager._plugin_skills["demo:plugin-fixture"] = {
        "path": md, "plugin": "demo", "bare_name": "plugin-fixture", "description": "fixture"}
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins, "_get_disabled_plugins", lambda: set())
    assert pinned_skill_error("worker", ["demo:plugin-fixture"]) is None
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="plugin", assignee="worker", skills=["demo:plugin-fixture"])
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: None)
        assert [row[0] for row in result.spawned] == [task_id]


def test_ambiguous_pin_uses_real_resolver_diagnostics(homes):
    _, worker = homes
    skill(worker / "external1", "duplicate")
    skill(worker / "external2", "duplicate")
    (worker / "config.yaml").write_text("skills:\n  external_dirs: [external1, external2]\n")
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="worker.*duplicate.*[Aa]mbiguous"):
            kb.create_task(conn, title="ambiguous", assignee="worker", skills=["duplicate"])


def test_preflight_is_resolution_only_and_restores_context(homes, monkeypatch):
    from agent.runtime_cwd import resolve_agent_cwd, reset_session_cwd, set_session_cwd
    from hermes_constants import get_hermes_home
    from hermes_cli.kanban_skill_preflight import pinned_skill_error
    from tools import skills_tool
    home, worker = homes
    skill(worker / "skills", "requires-setup", "required_environment_variables: [TEST_SECRET]\n")
    def forbid(*args, **kwargs):
        raise AssertionError("Preflight must not activate skills")
    monkeypatch.setattr(skills_tool, "_skill_readiness", forbid)
    monkeypatch.setattr(skills_tool, "_preprocess_skill", forbid)
    token = set_session_cwd(str(home))
    before = get_hermes_home()
    try:
        assert pinned_skill_error("worker", ["requires-setup"]) is None
        assert pinned_skill_error("worker", ["absent"]) is not None
        assert get_hermes_home() == before
        assert resolve_agent_cwd() == home
    finally:
        reset_session_cwd(token)


def test_skill_removed_after_create_blocks_dispatch(homes):
    _, worker = homes
    md = skill(worker / "skills", "removed")
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="removed", assignee="worker", skills=["removed"])
        md.unlink()
        spawns = []
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: spawns.append(a))
        assert result.auto_blocked == [task_id]
        assert not spawns


def test_tool_surface_reports_rejection(homes):
    from tools.kanban_tools import _handle_create
    result = json.loads(_handle_create({"title": "bad pin", "assignee": "worker",
                                        "skills": ["nonexistent-skill-xyz"]}))
    assert "worker" in result["error"] and "nonexistent-skill-xyz" in result["error"]


def test_cli_surface_rejects_pin(homes):
    from argparse import Namespace
    from hermes_cli.kanban import _cmd_create
    args = Namespace(title="bad pin", body=None, assignee="worker", created_by="test",
                     workspace="scratch", tenant=None, priority=0, parent=[],
                     skills=["nonexistent-skill-xyz"])
    with pytest.raises(ValueError, match="worker.*nonexistent-skill-xyz"):
        _cmd_create(args)


def test_no_pins_never_enters_profile_resolver(homes, monkeypatch):
    from hermes_cli.kanban_skill_preflight import pinned_skill_error
    from hermes_cli import profiles
    def forbid(*args, **kwargs):
        raise AssertionError("Unpinned tasks must not load catalogs")
    monkeypatch.setattr(profiles, "resolve_profile_env", forbid)
    assert pinned_skill_error("does-not-exist", None) is None
    with kbc.connect() as conn:
        kb.create_task(conn, title="unchanged", assignee="does-not-exist")


def test_create_idempotency_returns_existing_card_even_after_skill_removal(homes):
    _, worker = homes
    md = skill(worker / "skills", "once-present")
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="existing", assignee="worker",
                                 skills=["once-present"], idempotency_key="existing-pin")
        md.unlink()
        assert kb.create_task(conn, title="existing", assignee="worker",
                              skills=["once-present"], idempotency_key="existing-pin") == task_id


def test_multiple_missing_pins_appear_in_block_reason(homes):
    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="legacy", assignee="worker")
        conn.execute("UPDATE tasks SET skills=? WHERE id=?",
                     (json.dumps(["missing-one", "missing-two"]), task_id))
        conn.commit()
        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **kw: pytest.fail("must not spawn"))
        assert result.auto_blocked == [task_id]
        summary = conn.execute("SELECT summary FROM task_runs WHERE task_id=?", (task_id,)).fetchone()[0]
        assert all(name in summary for name in ("worker", "missing-one", "missing-two"))


@pytest.mark.parametrize("assignee", [None, "unavailable-profile"])
def test_pinned_skills_require_resolvable_assignee_profile(homes, assignee):
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="assignee.*nonexistent-skill-xyz"):
            kb.create_task(conn, title="bad assignee", assignee=assignee,
                           skills=["nonexistent-skill-xyz"])
        assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 0
