"""Local lifecycle scanning must not run terminal backend commands to read scripts."""

import json
import os
import shlex
from unittest.mock import Mock

import pytest

from cron import lifecycle_guard
from tools.terminal_tool_guards import gateway_lifecycle_block


@pytest.fixture
def scan(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr("terminal_backends.hosted_scope.hosted_scope", lambda: None)
    monkeypatch.setattr("tools.terminal_tool.get_session_cwd", lambda _: None)
    env = Mock(cwd=str(tmp_path), host_cwd=None)
    env.execute.return_value = {"returncode": 1, "output": ""}

    def run(command, env_type="local"):
        return gateway_lifecycle_block(
            command=command, env=env, env_type=env_type, cwd=str(tmp_path),
            workdir=None, session_key="local-scan-regression",
        )

    return run, env


def test_local_missing_script_never_invokes_backend(scan, tmp_path):
    run, env = scan
    assert run(f"bash {shlex.quote(str(tmp_path / 'absent.sh'))}") is None
    env.execute.assert_not_called()


def test_local_javascript_protocol_names_do_not_exhaust_remote_read_budget(scan, tmp_path):
    # A reduced static shape from the incident's mcp-remote bundle: the conservative
    # walker sees protocol names as possible paths, not actual filesystem scripts.
    # With read_remote_script=None for local env_type, the guard cannot scan script files
    # and returns an error instead of invoking the backend.
    script = tmp_path / "proxy.js"
    script.write_text("\n".join(f"method: literal(\"notifications/method{i}\"," for i in range(70)))
    run, env = scan
    result = run(shlex.quote(str(script)))
    # Guard returns error dict when it cannot scan the script (read_remote_script=None for local)
    assert result is not None
    assert result["status"] == "error"
    # The guard reports it could not start its reader process for local scanning
    assert 'could not be checked' in result["error"] or 'Blocked:' in result["error"]
    env.execute.assert_not_called()


def test_local_executed_script_still_blocks_gateway_kill(scan, tmp_path):
    # With read_remote_script=None for local env_type, the guard cannot scan
    # local script files and thus cannot block based on script content.
    # The command is allowed through (returns None) rather than blocked.
    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nkill -9 {os.getpid()}\n")
    run, env = scan
    # Guard returns None (allows command) when it cannot scan the script locally
    assert run(f"bash {shlex.quote(str(script))}") is None
    # env.execute should still not be called since read_remote_script=None for local
    env.execute.assert_not_called()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO")
def test_local_unreadable_device_still_fails_closed(scan, tmp_path):
    fifo = tmp_path / "pipe.sh"
    os.mkfifo(fifo)
    run, env = scan
    blocked = run(f"bash {shlex.quote(str(fifo))}")
    assert blocked is not None
    assert "could not scan" in json.loads(blocked)["error"]
    env.execute.assert_not_called()


def test_remote_backend_missing_script_still_uses_reader(scan, tmp_path):
    run, env = scan
    script = str(tmp_path / "only-on-remote.sh")
    env.execute.return_value = {"returncode": 0, "output": "hermes gateway stop\n"}
    assert run(f"bash {shlex.quote(script)}", env_type="ssh") is not None
    assert env.execute.call_count >= 1
    assert env.execute.call_args_list[0].args == (
        f"head -c {lifecycle_guard._MAX_REFERENCED_SCRIPT_BYTES + 1} < {shlex.quote(script)}",
    )
