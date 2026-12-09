"""Emitted decomposer bodies carry the outcome-neutral reporting lines (t_d1f451a5)."""

from __future__ import annotations

import json as jsonlib

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_decompose as decomp

from tests.hermes_cli.test_kanban_decompose import (
    _patch_aux_client,
    _patch_list_profiles,
    kanban_home,
)

RULE = ("Report all valid results regardless of outcome — failed approaches, null/negative results "
        "and things you couldn't verify count as full deliverables.")
CAL = "A non-significant result is 'not shown', not 'no effect'."


def _run(tid, payload, names):
    patches = _patch_list_profiles(names)
    for p in patches:
        p.start()
    try:
        with _patch_aux_client(jsonlib.dumps(payload)):
            return decomp.decompose_task(tid, author="me")
    finally:
        for p in patches:
            p.stop()


def test_fanout_children_bodies_carry_reporting_lines_once(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship a feature", triage=True)
    payload = {"fanout": True, "rationale": "split", "tasks": [
        {"title": "research", "body": "look it up", "assignee": "researcher", "parents": []},
        {"title": "build", "body": f"code it\n{RULE}", "assignee": "engineer", "parents": [0]},
        {"title": "empty", "body": "", "assignee": "engineer", "parents": []},
    ]}
    outcome = _run(tid, payload, ["orchestrator", "researcher", "engineer"])
    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        bodies = [kb.get_task(conn, c).body for c in outcome.child_ids]
    for body in bodies:
        lines = body.splitlines()
        assert lines.count(RULE) == 1 and lines.count(CAL) == 1, body
    assert bodies[0].startswith("look it up")


def test_single_promotion_body_carries_reporting_lines(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", body="orig", triage=True)
    outcome = _run(tid, {"fanout": False, "title": "better title"}, ["orchestrator"])
    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        body = kb.get_task(conn, tid).body
    assert body.splitlines()[0] == "orig"
    assert RULE in body.splitlines() and CAL in body.splitlines()


def test_reporting_body_idempotent():
    once = decomp._reporting_body("x")
    assert decomp._reporting_body(once) == once
    assert decomp._reporting_body(None) == f"{RULE}\n{CAL}"
