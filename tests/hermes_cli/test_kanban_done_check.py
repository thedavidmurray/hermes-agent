"""Done-claim code gate: commit exists, diff touches claimed files, test command re-runs green."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from hermes_cli import kanban_done_check as dc


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@example.invalid")
    _git(r, "config", "user.name", "t")
    (r / "a.py").write_text("x = 1\n")
    _git(r, "add", "a.py")
    _git(r, "commit", "-qm", "base")
    (r / "a.py").write_text("x = 2\n")
    (r / "b.py").write_text("y = 1\n")
    _git(r, "add", "a.py", "b.py")
    _git(r, "commit", "-qm", "change")
    # keep discovery off the host's real repos
    empty = tmp_path / "roots"
    empty.mkdir()
    monkeypatch.setenv("HERMES_DONE_CHECK_REPO_ROOTS", str(empty))
    dc._discovery_cache.clear()
    return r


def head(repo):
    return _git(repo, "rev-parse", "HEAD")


def test_no_code_claims_is_skip(repo):
    assert dc.run_code_check({"summary": "researched X"}).verdict == "skip"


def test_valid_commit_and_files_pass(repo):
    res = dc.run_code_check({"repo": str(repo), "commit": head(repo),
                             "changed_files": ["a.py", "b.py"]}, run_tests=False)
    assert res.verdict == "pass", res.reasons
    assert sorted(res.files_checked) == ["a.py", "b.py"]


def test_missing_commit_blocks(repo):
    res = dc.run_code_check({"repo": str(repo), "commit": "deadbeefdeadbeefdeadbeef"},
                            run_tests=False)
    assert res.verdict == "block"
    assert "not found" in res.reasons[0]


def test_commit_not_touching_claimed_file_blocks(repo):
    (repo / "c.py").write_text("z = 1\n")
    _git(repo, "add", "c.py")
    _git(repo, "commit", "-qm", "c only")
    res = dc.run_code_check({"repo": str(repo), "commit": head(repo),
                             "changed_files": ["a.py"]}, run_tests=False)
    assert res.verdict == "block", res.as_dict()


def test_untracked_existing_file_is_not_a_block(repo):
    (repo / "local.env").write_text("K=v\n")
    res = dc.run_code_check({"repo": str(repo), "commit": head(repo),
                             "changed_files": ["a.py", "local.env"]}, run_tests=False)
    assert res.verdict == "pass", res.reasons
    assert any("outside git" in w for w in res.warnings)


def test_files_without_commit_or_repo_fail_open(repo, tmp_path):
    res = dc.run_code_check({"changed_files": ["nowhere/ghost.py"]},
                            workspace_path=str(tmp_path / "scratch"), run_tests=False)
    assert res.verdict != "block", res.reasons


def test_commit_found_by_discovery_when_cited_repo_is_wrong(repo, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    monkeypatch.setenv("HERMES_DONE_CHECK_REPO_ROOTS", str(tmp_path / "*"))  # roots are globs
    dc._discovery_cache.clear()
    res = dc.run_code_check({"repo": str(other), "commit": head(repo),
                             "changed_files": ["a.py"]}, run_tests=False)
    assert res.verdict == "pass", res.reasons
    assert res.repo and res.repo.endswith("repo")


def test_test_command_rerun_gates(repo):
    ok = dc.run_code_check({"repo": str(repo), "commit": head(repo),
                            "test_command": f"{sys.executable} -c 'pass'"})
    assert ok.verdict == "pass" and ok.test_exit == 0, ok.as_dict()
    bad = dc.run_code_check({"repo": str(repo), "commit": head(repo),
                             "test_command": f"{sys.executable} -c 'raise SystemExit(3)'"})
    assert bad.verdict == "block" and bad.test_exit == 3


def test_gate_completion_enforce_raises_and_logs(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DONE_CHECK", "enforce")
    monkeypatch.chdir(tmp_path)  # gate_completion uses cwd as a fallback repo
    monkeypatch.setattr(dc, "log_dir", lambda board=None: tmp_path / "log")
    events = []

    class KB:
        class _Txn:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def write_txn(self, conn):
            return self._Txn()

        def _append_event(self, conn, tid, kind, payload):
            events.append((tid, kind, payload))

    task = type("T", (), {"workspace_path": None})()
    probe = dc.run_code_check({"repo": str(repo), "commit": "deadbeef0"}, run_tests=False)
    assert probe.verdict == "block", probe.as_dict()
    with pytest.raises(dc.DoneCheckRejected):
        dc.gate_completion(KB(), None, task, "t_x", {"repo": str(repo), "commit": "deadbeef0"})
    rows = [json.loads(line) for line in (tmp_path / "log" / "code.jsonl").read_text().splitlines()]
    assert rows[-1]["id"] == "t_x" and rows[-1]["enforced"] is True
    assert events and events[-1][1] == "done_check"

    monkeypatch.setenv("HERMES_KANBAN_DONE_CHECK", "shadow")
    res = dc.gate_completion(KB(), None, task, "t_y", {"repo": str(repo), "commit": "deadbeef0"})
    assert res.verdict == "block"  # recorded, not enforced


def test_acceptance_criteria_one_question_per_sentence():
    body = ("GOAL: x\n\nDONE WHEN: code layer runs on every completion for 3 days. "
            "Jev answers logged for every completion. Calibration report written.\n\nNOTES: y")
    crit = dc.acceptance_criteria(body)
    assert len(crit) == 3, crit
    q = dc.build_questions(crit)
    assert {"c1", "c2", "c3"} <= set(q)
