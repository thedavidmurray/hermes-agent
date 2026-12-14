"""Programmatic reads need bytes, not references to earlier conversation messages."""
import json
import time

import pytest

from tools.code_execution_rpc import _handle_rpc_request
from tools.file_tools import read_file_tool


def rpc_read(path, task_id, args=None):
    from tools.code_execution_rpc import _default_dispatch

    return json.loads(_handle_rpc_request(
        {"tool": "read_file", "args": args or {"path": str(path)}},
        allowed_tools=frozenset({"read_file"}), tool_call_counter=[0],
        max_tool_calls=20, dispatch=_default_dispatch(task_id), tool_call_log=[],
        call_start=time.monotonic(), where="test",
    ))


def test_rpc_reads_remain_parseable_after_conversational_read(tmp_path):
    path = tmp_path / "source.json"
    path.write_text('{"value": 7}\n')
    owner = "programmatic-read-content"
    assert "content" in json.loads(read_file_tool(str(path), task_id=owner))
    for _ in range(6):
        result = rpc_read(path, owner)
        assert not result.get("error"), result
        content = "\n".join(line.split("|", 1)[1] for line in result["content"].splitlines())
        assert json.loads(content) == {"value": 7}
    # A programmatic call must not disable dedup for ordinary model-facing reads.
    direct = json.loads(read_file_tool(str(path), task_id=owner))
    assert direct.get("dedup") is True
    assert direct["content_returned"] is False


def test_rpc_read_scope_resets_after_dispatch_exception(tmp_path, monkeypatch):
    path = tmp_path / "reference.txt"
    path.write_text("real content\n")
    owner = "programmatic-read-reset"
    read_file_tool(str(path), task_id=owner)

    def fail(*args, **kwargs):
        raise RuntimeError("dispatch fixture")

    with monkeypatch.context() as patcher:
        patcher.setattr("tools.calls.handle_function_call", fail)
        assert rpc_read(path, owner) == {"error": "dispatch fixture"}
    assert json.loads(read_file_tool(str(path), task_id=owner)).get("dedup") is True


def test_real_kernel_reads_same_region_across_cells(tmp_path, monkeypatch):
    from tools.code_execution_tool import execute_code
    from tools.code_kernel import shutdown_all_kernels

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr("tools.code_execution_tool._load_config", lambda: {
        "mode": "strict", "timeout": 30, "max_tool_calls": 10,
    })
    path = tmp_path / "payload.txt"
    path.write_text("kernel payload\n")
    owner = "programmatic-read-kernel"
    read_file_tool(str(path), task_id=owner)
    code = (
        "from hermes_tools import read_file\n"
        f"for i in range(6):\n    assert 'kernel payload' in read_file({str(path)!r})['content']\n"
        "print('six reads OK')"
    )
    try:
        for _ in range(2):
            result = json.loads(execute_code(code, task_id=owner, enabled_tools=["read_file"]))
            assert result["status"] == "success", result
            assert result["tool_calls_made"] == 6
            assert "six reads OK" in result["output"]
    finally:
        shutdown_all_kernels()


@pytest.mark.parametrize("kind", ["missing", "binary"])
def test_rpc_read_keeps_errors(tmp_path, kind):
    path = tmp_path / ("missing.txt" if kind == "missing" else "image.png")
    if kind == "binary":
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
    result = rpc_read(path, "programmatic-read-errors-" + kind)
    assert result.get("error"), result
    assert not result.get("content")
