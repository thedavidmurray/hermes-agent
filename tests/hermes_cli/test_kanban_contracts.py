"""Offline contract pilot tests: real SQLite triggers and canonical claim/edit paths."""
import hashlib
import json
import sqlite3

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_contracts as cp

BODY = "OBJECTIVE: fixture\nVERIFICATION: run exact check\nACCEPTANCE CRITERIA: all cases pass\nKNOWLEDGE: notes\n"
NEW = BODY.replace("run exact check", "run equivalent check")


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    kb.init_db()
    with kbc.connect() as conn:
        cp.install(conn)
        tid = kb.create_task(conn, title="synthetic", body=BODY, assignee="worker")
        pilot = cp.Pilot(conn)
        with pilot.actor("owner", "owner-session", "test"):
            pilot.enroll(tid, owner="owner", coordinator="coordinator", verifier="verifier", assets=[])
        yield conn, tid, pilot


def claim(board):
    conn, tid, pilot = board
    assert kb.claim_task(conn, tid)
    return pilot.latest(tid)


def propose(board, key="p1", body=NEW):
    _, tid, pilot = board
    with pilot.actor("worker", "worker-session", "test"):
        return pilot.propose(tid, body, expected_revision=pilot.latest(tid)["id"], key=key,
                             counterexample={"input": "fixture", "expected": "portable check", "observed": "old tool unavailable"})


def decide(board, proposal, **changes):
    _, _, pilot = board
    verdict = dict(necessary=True, non_weakening=True, small=True, reason="Equivalent coverage, concrete reproducer.")
    verdict.update(changes)
    with pilot.actor("critic", "fresh-critic-session", "test"):
        return pilot.decide(proposal, **verdict, exposed=False, fresh=True)


def apply(board, proposal):
    _, _, pilot = board
    with pilot.actor("coordinator", "coordinator-session", "test"):
        return pilot.apply(proposal)


def test_inert_registration_does_not_install_or_enroll(tmp_path):
    conn = sqlite3.connect(tmp_path / "inert.sqlite", isolation_level=None)
    cp.register(conn)
    assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []
    conn.close()


def test_claim_freezes_before_delivery_and_body_edits_are_audited(board):
    conn, tid, pilot = board
    before = claim(board)
    assert before["kind"] == "freeze"
    assert before["after_body"] == BODY
    assert before["after_hash"] == hashlib.sha256(BODY.encode()).hexdigest()
    assert before["freeze_point"].startswith("run-insert:")
    with pilot.actor("worker", "worker-session", "test"):
        assert kb.edit_task(conn, tid, body=BODY)  # exact unchanged write
        assert kb.edit_task(conn, tid, body=BODY.replace("fixture", "clarification"))
    after = pilot.latest(tid)
    assert after["before_body"] == BODY
    assert after["actor"] == "worker"
    assert json.loads(after["identity"])["source"] == "test"
    assert json.loads(after["protected"]) == json.loads(before["protected"])
    with pilot.actor("worker", "worker-session", "test"), pytest.raises(sqlite3.DatabaseError):
        kb.edit_task(conn, tid, body=NEW)
    assert kb.get_task(conn, tid).body == after["after_body"]
    assert pilot.original(tid)["id"] == before["id"]


@pytest.mark.parametrize("bad", ["no sections", "VERIFICATION: x", "ACCEPTANCE: x", "VERIFICATION: x\nVERIFICATION: y\nACCEPTANCE: z", "VERIFICATION:\nACCEPTANCE: z", "VERIFICATION: x\nACCEPTANCE: ", "```\nVERIFICATION: x\n```\nACCEPTANCE: z", "VERIFICATION: x\nACCEPTANCE: z\nAcceptance criteria: second"])
def test_ambiguous_missing_empty_fails_closed_at_claim(board, bad):
    conn, tid, pilot = board
    with pilot.actor("owner", "owner-session", "test"):
        kb.edit_task(conn, tid, body=bad)
    with pytest.raises(sqlite3.DatabaseError):
        kb.claim_task(conn, tid)
    assert conn.execute("SELECT count(*) FROM task_runs WHERE task_id=?", (tid,)).fetchone()[0] == 0
    assert kb.get_task(conn, tid).current_run_id is None


@pytest.mark.parametrize("bad", ["VERIFICATION: x\nACCEPTANCE: z\nVerification: hidden", "VERIFICATION: x\nACCEPTANCE: z\nAcceptance criteria: hidden", "VERIFICATION: x\nACCEPTANCE: z\n```", "VERIFICATION: x\nACCEPTANCE: z\n<!-- secret -->", "VERIFICATION: x\nACCEPTANCE: z\nＶＥＲＩＦＩＣＡＴＩＯＮ: other"])
def test_unsupported_syntax_cannot_hide_protected_sections(bad):
    with pytest.raises(cp.ContractError):
        cp.extract(bad)


def test_markdown_headers_and_colon_labels_supported():
    assert cp.extract("## Verification\ncheck\n## Acceptance Criteria\nall\n## Knowledge\nnotes") == {"verification": "check", "acceptance": "all"}


def test_raw_writer_and_unbound_changed_write_fail_closed(board):
    conn, tid, _ = board
    claim(board)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE tasks SET body=? WHERE id=?", (NEW, tid))
    # Even raw connections without helper registration cannot bypass persistent triggers.
    filename = conn.execute("PRAGMA database_list").fetchone()[2]
    raw = sqlite3.connect(filename, isolation_level=None)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            raw.execute("UPDATE tasks SET body=? WHERE id=?", (NEW, tid))
    finally:
        raw.close()


def test_unenrolled_cards_unchanged(board):
    conn, _, _ = board
    tid = kb.create_task(conn, title="normal", body="unstructured", assignee="worker")
    kb.claim_task(conn, tid)
    kb.edit_task(conn, tid, body="still unstructured")
    assert kb.get_task(conn, tid).body == "still unstructured"


def test_update_or_replace_cannot_overwrite_enrolled_id_from_other_card(board):
    conn, tid, pilot = board
    original = claim(board)
    other = kb.create_task(conn, title="other", body="unprotected", assignee="worker")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE OR REPLACE tasks SET id=? WHERE id=?", (tid, other))
    kept = kb.get_task(conn, tid)
    untouched = kb.get_task(conn, other)
    assert kept is not None and kept.body == BODY
    assert untouched is not None and untouched.body == "unprotected"
    assert pilot.latest(tid)["id"] == original["id"]


def test_blind_packet_is_allowlist_and_records_exposure(board):
    conn, tid, pilot = board
    claim(board)
    pid = propose(board)
    with pilot.actor("verifier", "verifier-session", "test"):
        pilot.attest(pid, reference="sanitizer-fixture-1")
    packet = pilot.packet(pid)
    assert set(packet) == {"original_contract", "minimal_diff", "counterexample"}
    serialized = json.dumps(packet)
    for secret in (tid, "worker-session", "OBJECTIVE", "KNOWLEDGE", "attempt", "history"):
        assert secret not in serialized
    assert "run equivalent check" in serialized
    decide(board, pid)
    record = dict(conn.execute("SELECT * FROM contract_decisions WHERE proposal_id=?", (pid,)).fetchone())
    assert record["critic"] == "critic"
    assert json.loads(record["exposure"]) == {"exposed": False, "fresh": True}
    assert record["packet_hash"] == cp.digest(cp.canonical(packet))
    applied = apply(board, pid)
    assert pilot.latest(tid)["id"] == applied
    assert kb.get_task(conn, tid).body == NEW
    assert apply(board, pid) == applied  # successful duplicate is idempotent


def test_packet_requires_independent_attestation(board):
    _, _, pilot = board
    claim(board)
    pid = propose(board)
    with pytest.raises(cp.ContractError, match="attestation"):
        pilot.packet(pid)
    with pilot.actor("worker", "worker-session", "test"), pytest.raises(cp.ContractError):
        pilot.attest(pid, reference="self-sanitized")


def prepare(board):
    _, _, pilot = board
    claim(board)
    pid = propose(board)
    with pilot.actor("verifier", "verifier-session", "test"):
        pilot.attest(pid, reference="sanitized")
    return pid


@pytest.mark.parametrize("field", ["necessary", "non_weakening", "small"])
def test_each_separate_verdict_required(board, field):
    _, _, pilot = board
    pid = prepare(board)
    decide(board, pid, **{field: False})
    with pytest.raises(cp.ContractError, match="approved"):
        apply(board, pid)
    assert pilot.metrics()["coverage_loss_rejections"] == (1 if field == "non_weakening" else 0)


@pytest.mark.parametrize("identity,session,exposed,fresh", [("worker", "new", False, True), ("critic", "new", True, True), ("critic", "new", False, False), ("owner", "new", False, True)])
def test_nonblind_or_worker_cannot_approve(board, identity, session, exposed, fresh):
    _, _, pilot = board
    pid = prepare(board)
    with pilot.actor(identity, session, "test"), pytest.raises(cp.ContractError):
        pilot.decide(pid, necessary=True, non_weakening=True, small=True,
                     reason="fixture", exposed=exposed, fresh=fresh)


def test_duplicate_submission_and_decision_bound_to_exact_payload(board):
    pid = prepare(board)
    assert propose(board) == pid
    with pytest.raises(cp.ContractError, match="idempotency"):
        propose(board, body=NEW.replace("equivalent", "different"))
    decision = decide(board, pid)
    assert decide(board, pid) == decision
    with pytest.raises(cp.ContractError, match="replay"):
        decide(board, pid, small=False)


def test_stale_decision_after_nonprotected_write_and_replay_after_later_change(board):
    conn, tid, pilot = board
    pid = prepare(board)
    decide(board, pid)
    with pilot.actor("worker", "worker-session", "test"):
        kb.edit_task(conn, tid, body=BODY.replace("fixture", "new objective"))
    with pytest.raises(cp.ContractError, match="stale"):
        apply(board, pid)
    assert kb.get_task(conn, tid).body != NEW


def test_replay_after_applied_then_edited_rejected(board):
    conn, tid, pilot = board
    pid = prepare(board)
    decide(board, pid)
    apply(board, pid)
    with pilot.actor("worker", "worker-session", "test"):
        kb.edit_task(conn, tid, body=NEW.replace("fixture", "later objective"))
    with pytest.raises(cp.ContractError, match="stale"):
        apply(board, pid)


def test_owner_reset_preserves_original_and_waives_never_passes(board):
    _, tid, pilot = board
    original = claim(board)
    with pilot.actor("worker", "worker-session", "test"), pytest.raises(cp.ContractError):
        pilot.reset(tid, NEW, expected_revision=original["id"], reference="self", assets=[])
    with pilot.actor("owner", "owner-session", "test"):
        revision = pilot.reset(tid, NEW, expected_revision=original["id"], reference="owner-approval-fixture", assets=[])
    assert pilot.latest(tid)["id"] == revision
    assert pilot.original(tid)["id"] == original["id"]
    latest = pilot.latest(tid)
    assert latest["kind"] == "owner_reset"
    assert json.loads(latest["authorization"])["prior_checks"] == "waived_not_passed"
    assert latest["before_body"] == BODY


def test_legacy_requires_declared_freeze_point(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="legacy", body=BODY, assignee="worker")
        kb.claim_task(conn, tid)
        cp.install(conn)
        pilot = cp.Pilot(conn)
        with pilot.actor("owner", "owner-session", "test"):
            with pytest.raises(cp.ContractError, match="migration"):
                pilot.enroll(tid, owner="owner", coordinator="coordinator", verifier="verifier", assets=[])
            pilot.enroll(tid, owner="owner", coordinator="coordinator", verifier="verifier", assets=[], migration="migration-now-not-historical")
        assert pilot.original(tid)["freeze_point"] == "migration-now-not-historical"


def test_pinned_verifier_asset_drift_blocks_claim_and_application(board, tmp_path):
    conn, tid, pilot = board
    asset = tmp_path / "oracle.py"
    asset.write_text("assert True\n")
    pins = [{"path": str(asset), "sha256": cp.digest(asset.read_text()), "owner": "verifier"}]
    original = claim(board)
    with pilot.actor("owner", "owner-session", "test"):
        pilot.reset(tid, BODY, expected_revision=original["id"], reference="pin oracle", assets=pins)
    assert pilot.check_assets(tid) is True
    asset.write_text("assert False\n")
    with pytest.raises(cp.ContractError, match="asset"):
        pilot.check_assets(tid)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("INSERT INTO task_runs(task_id,profile,status,started_at) VALUES(?, 'worker', 'running', 123)", (tid,))


@pytest.mark.parametrize("table", ["contract_policies", "contract_revisions", "contract_proposals", "contract_attestations", "contract_decisions", "contract_applications"])
def test_audit_tables_cannot_update_or_delete(board, table):
    conn, _, _ = board
    pid = prepare(board)
    decide(board, pid)
    apply(board, pid)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute(f"UPDATE {table} SET task_id=task_id") if table in ("contract_policies", "contract_revisions", "contract_proposals") else conn.execute(f"DELETE FROM {table}")


def test_same_critic_session_cannot_review_second_proposal(board):
    _, _, pilot = board
    pid = prepare(board)
    decide(board, pid)
    other = propose(board, key="p2")
    with pilot.actor("verifier", "verifier-session", "test"):
        pilot.attest(other, reference="sanitized")
    with pytest.raises(cp.ContractError, match="fresh"):
        decide(board, other)


def test_metrics_are_observed_not_fabricated(board):
    _, _, pilot = board
    pid = prepare(board)
    decide(board, pid, non_weakening=False)
    metrics = pilot.metrics()
    assert metrics["enrolled_cards"] == 1
    assert metrics["proposals"] == 1
    assert metrics["coverage_loss_rejections"] == 1
    assert metrics["mean_review_latency_seconds"] >= 0
    assert metrics["proposal_cards"] == 1
    assert metrics["proposal_frequency_per_frozen_card"] == 1


@pytest.mark.parametrize("route", ["cli_db", "auto_spec", "dashboard_sql"])
def test_all_body_write_routes_reject_protected_edits(board, route):
    conn, tid, pilot = board
    claim(board)
    with pilot.actor("worker", "worker-session", route):
        if route == "auto_spec":
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (tid,))
        with pytest.raises(sqlite3.DatabaseError):
            if route == "cli_db":
                kb.edit_task(conn, tid, body=NEW)
            elif route == "auto_spec":
                kb.specify_triage_task(conn, tid, body=NEW, author="worker")
            else:
                from plugins.kanban.dashboard.plugin_api import UpdateTaskBody, _patch_title_body
                _patch_title_body(conn, tid, UpdateTaskBody(body=NEW), None)
    assert kb.get_task(conn, tid).body == BODY


@pytest.mark.parametrize("bad", [
    "VERIFICATION: x\nACCEPTANCE: y\nVERIFICA\u200bTION: hidden",
    "VERIFICATION: x\nACCEPTANCE: y\nAcceptance checks: hidden",
    "VERIFICATION: x\nACCEPTANCE: y\nMystery: z",
])
def test_unknown_or_invisible_labels_fail_closed(bad):
    with pytest.raises(cp.ContractError):
        cp.extract(bad)


@pytest.mark.parametrize("table", cp._TABLES)
def test_replace_cannot_delete_audit_via_alternate_unique_key(board, table):
    conn, _, _ = board
    pid = prepare(board)
    decide(board, pid)
    apply(board, pid)
    columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    values = ["id+100" if col == "id" and table != "contract_revisions" else col for col in columns]
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        conn.execute(f"INSERT OR REPLACE INTO {table} ({','.join(columns)}) SELECT {','.join(values)} FROM {table} LIMIT 1")


@pytest.mark.parametrize("statement", [
    "DELETE FROM tasks WHERE id=?",
    "UPDATE tasks SET id='renamed' WHERE id=?",
    "INSERT OR REPLACE INTO tasks SELECT * FROM tasks WHERE id=?",
])
def test_enrolled_task_cannot_be_removed_replaced_or_renamed(board, statement):
    conn, tid, _ = board
    claim(board)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(statement, (tid,))
    assert kb.get_task(conn, tid).body == BODY


def test_stale_decision_rejected_before_verdict_insert(board):
    conn, tid, pilot = board
    pid = prepare(board)
    with pilot.actor("worker", "worker-session", "test"):
        kb.edit_task(conn, tid, body=BODY.replace("fixture", "new objective"))
    with pytest.raises(cp.ContractError, match="stale"):
        decide(board, pid)
    assert conn.execute("SELECT count(*) FROM contract_decisions").fetchone()[0] == 0


def test_attestation_is_idempotent_but_conflict_rejected(board):
    _, _, pilot = board
    pid = prepare(board)
    with pilot.actor("verifier", "verifier-session", "test"):
        first = pilot.attest(pid, reference="sanitized")
        assert pilot.attest(pid, reference="sanitized") == first
        with pytest.raises(cp.ContractError, match="replay"):
            pilot.attest(pid, reference="changed")


def test_packet_rejects_unfiltered_worker_narrative(board):
    _, tid, pilot = board
    claim(board)
    with pilot.actor("worker", "worker-session", "test"), pytest.raises(cp.ContractError, match="counterexample"):
        pilot.propose(tid, NEW, expected_revision=pilot.latest(tid)["id"], key="leak",
                      counterexample={"input": "x", "expected": "y", "observed": "z", "worker_narrative": "my implementation passed"})


def test_non_small_outside_contract_change_requires_owner_reset(board):
    _, _, pilot = board
    claim(board)
    pid = propose(board, body=NEW.replace("fixture", "changed objective"))
    with pilot.actor("verifier", "verifier-session", "test"):
        pilot.attest(pid, reference="sanitized")
    decide(board, pid)
    with pytest.raises(cp.ContractError, match="owner reset"):
        apply(board, pid)


def test_asset_pin_drift_between_approval_and_apply_rejected(board, tmp_path):
    conn, tid, pilot = board
    original = claim(board)
    asset = tmp_path / "independent_oracle.py"
    asset.write_text("assert True\n")
    pins = [{"path": str(asset), "sha256": cp.digest(asset.read_text()), "owner": "verifier"}]
    with pilot.actor("owner", "owner-session", "test"):
        pilot.reset(tid, BODY, expected_revision=original["id"], reference="pin", assets=pins)
    pid = propose(board)
    with pilot.actor("verifier", "verifier-session", "test"):
        pilot.attest(pid, reference="sanitized")
    decide(board, pid)
    asset.write_text("assert False\n")
    with pytest.raises(cp.ContractError, match="asset"):
        apply(board, pid)
    assert kb.get_task(conn, tid).body == BODY


def test_repeated_protected_text_outside_section_does_not_confuse_scope(board):
    conn, tid, pilot = board
    with pilot.actor("owner", "owner-session", "test"):
        kb.edit_task(conn, tid, body=BODY.replace("fixture", "run exact check"))
    claim(board)
    task = kb.get_task(conn, tid)
    assert task is not None and task.body is not None
    pid = propose(board, body=task.body.replace("VERIFICATION: run exact check", "VERIFICATION: run equivalent check"))
    with pilot.actor("verifier", "verifier-session", "test"):
        pilot.attest(pid, reference="sanitized")
    decide(board, pid)
    apply(board, pid)
    task = kb.get_task(conn, tid)
    assert task is not None and task.body is not None
    assert "OBJECTIVE: run exact check" in task.body


@pytest.mark.parametrize("session", ["worker-session", "verifier-session"])
def test_renaming_critic_cannot_reuse_exposed_session(board, session):
    _, _, pilot = board
    pid = prepare(board)
    with pilot.actor("new-critic-name", session, "test"), pytest.raises(cp.ContractError, match="fresh"):
        pilot.decide(pid, necessary=True, non_weakening=True, small=True, reason="ok", exposed=False, fresh=True)


def test_second_registered_connection_can_claim_and_cannot_edit_without_identity(board):
    conn, tid, pilot = board
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    other = sqlite3.connect(path, isolation_level=None)
    other.row_factory = sqlite3.Row
    cp.register(other)
    try:
        assert kb.claim_task(other, tid)
        assert pilot.original(tid)["after_body"] == BODY
        with pytest.raises(sqlite3.DatabaseError):
            kb.edit_task(other, tid, body=NEW)
    finally:
        other.close()

