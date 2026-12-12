"""Regressions for execute_code after a worker's process cwd is removed."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.tools._child_env_fixtures import child_env


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("terminal_exists", [True, False])
def test_real_kernel_runs_and_reuses_state_after_process_cwd_deleted(child_env, terminal_exists):
    # Isolate the actual deleted cwd in a subprocess: mocking getcwd also affects
    # the test suite's filesystem guard, obscuring whether isdir really succeeds.
    doomed = child_env / "doomed"
    doomed.mkdir()
    witness = child_env / "witness.txt"
    witness.write_text("deleted-cwd RPC witness", encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    script = r'''
import json, os, sys
from tools.code_execution_env import _resolve_child_cwd
from tools.code_kernel import execute_in_session_kernel, shutdown_all_kernels

doomed, witness, terminal_exists = sys.argv[1:]
terminal = os.path.dirname(doomed) if terminal_exists == "True" else doomed
os.environ["TERMINAL_CWD"] = terminal
os.chdir(doomed)
os.rmdir(doomed)
try:
    os.getcwd()
except FileNotFoundError:
    pass
else:
    raise AssertionError("probe did not reproduce a deleted process cwd")
try:
    cwd = _resolve_child_cwd("project", "")
    # Empty means the kernel supplies its own staging dir.
    assert cwd == (terminal if terminal_exists == "True" else ""), cwd
    assert _resolve_child_cwd("strict", "staging") == "staging"
    kwargs = dict(task_id="deleted-cwd-test", mode="project", child_python=sys.executable,
                  child_cwd=cwd, sandbox_tools=frozenset({"read_file"}),
                  timeout=30, max_tool_calls=5, is_interrupted=lambda: False)
    first = json.loads(execute_in_session_kernel(
        "from hermes_tools import read_file\n"
        "value = read_file(" + repr(witness) + ")[\"content\"]\n"
        "print(value)", reset=True, **kwargs))
    assert first["status"] == "success", first
    assert "deleted-cwd RPC witness" in first["output"], first
    second = json.loads(execute_in_session_kernel("print(value)", reset=False, **kwargs))
    assert second["status"] == "success", second
    assert "deleted-cwd RPC witness" in second["output"], second
    assert second["kernel"]["reused"] is True, second
    print(json.dumps({"status": second["status"], "reused": True, "rpc": True}))
finally:
    shutdown_all_kernels()
'''
    result = subprocess.run(
        [sys.executable, "-c", script, str(doomed), str(witness), str(terminal_exists)],
        cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)},
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == {"status": "success", "reused": True, "rpc": True}
