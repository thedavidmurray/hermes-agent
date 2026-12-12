"""A disconnected reply is quiet; protocol and durable-write failures are not."""

import asyncio
import json
import logging

import pytest
from starlette.websockets import WebSocketDisconnect

from tui_gateway import server
from tui_gateway import ws as ws_mod


def _disconnect_before_reply(monkeypatch, *, method, failure, ready_failure=False):
    async def scenario():
        peer_closed = asyncio.Event()
        inbound = [json.dumps({"jsonrpc": "2.0", "id": 3, "method": method})]

        class Socket:
            async def accept(self):
                pass

            async def receive_text(self):
                if inbound:
                    return inbound.pop()
                peer_closed.set()
                raise WebSocketDisconnect()

            async def send_text(self, line):
                if ready_failure or json.loads(line).get("id") == 3:
                    assert ready_failure or peer_closed.is_set()
                    raise failure

            async def close(self):
                pass

        async def dispatch(*_args):
            await peer_closed.wait()
            return {"jsonrpc": "2.0", "id": 3, "result": {}}

        monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
        await asyncio.wait_for(ws_mod.handle_ws(Socket()), 5)

    monkeypatch.setattr(ws_mod, "_note_dashboard_client_activity", lambda **_kw: None)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "resolve_skin_snapshot", lambda: ({}, "etag-1", ("sig",)))
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_release_wake_for_transport", lambda *_a: None)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda *_a, **_kw: (0, 0))
    asyncio.run(scenario())


@pytest.mark.parametrize("method", ["client.capabilities", "client.hello", "sessions.list"])
def test_empty_disconnect_before_reply_is_one_informational_event(monkeypatch, caplog, method):
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    _disconnect_before_reply(monkeypatch, method=method, failure=WebSocketDisconnect())
    records = [r for r in caplog.records if r.name == ws_mod.__name__]
    assert not [r for r in records if r.levelno >= logging.WARNING]
    quiet = [r for r in records if "peer gone before reply" in r.getMessage()]
    assert len(quiet) == 1
    assert f"method={method}" in quiet[0].getMessage()
    assert "id=3" in quiet[0].getMessage()
    assert any("ws closed" in r.getMessage() and "send_failures=1" in r.getMessage() for r in records)


@pytest.mark.parametrize(
    ("method", "failure", "ready_failure", "expected"),
    [
        ("client.capabilities", RuntimeError("Unexpected ASGI message 'websocket.send' after close"), False,
         "ws send failed"),
        ("client.hello", RuntimeError("Unexpected ASGI message 'websocket.send' after close"), False,
         "ws send failed"),
        ("client.capabilities", WebSocketDisconnect(reason="protocol failure"), False, "ws send failed"),
        ("client.hello", WebSocketDisconnect(reason="protocol failure"), False, "ws send failed"),
        ("worker.persist", WebSocketDisconnect(), False, "ws response send failed"),
        ("prompt.receipt", WebSocketDisconnect(), False, "ws response send failed"),
        ("client.capabilities", WebSocketDisconnect(), True, "ws ready frame send failed"),
        ("client.hello", WebSocketDisconnect(), True, "ws ready frame send failed"),
        ([], WebSocketDisconnect(), False, "ws send failed"),
        ({}, WebSocketDisconnect(), False, "ws send failed"),
        ([], RuntimeError("Unexpected ASGI message 'websocket.send' after close"), False,
         "ws send failed"),
        ({}, RuntimeError("Unexpected ASGI message 'websocket.send' after close"), False,
         "ws send failed"),
    ],
)
def test_other_send_failures_still_warn(monkeypatch, caplog, method, failure, ready_failure, expected):
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    _disconnect_before_reply(monkeypatch, method=method, failure=failure, ready_failure=ready_failure)
    warnings = [r.getMessage() for r in caplog.records if r.name == ws_mod.__name__ and r.levelno >= logging.WARNING]
    assert any(expected in message for message in warnings)
    assert "peer gone before reply" not in caplog.text


@pytest.mark.parametrize(
    ("first_method", "queued_method"),
    [
        ("session.transcript", "worker.persist"),
        ("session.transcript", "prompt.receipt"),
        ("client.hello", "gateway.ping"),
    ],
)
def test_concurrent_quiet_reply_does_not_silence_queued_critical_reply(
    caplog, first_method, queued_method,
):
    """A queued writer must not inherit the first writer's quiet-disconnect outcome."""
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)

    async def scenario():
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        sent_ids = []

        class Socket:
            async def send_text(self, line):
                req_id = json.loads(line)["id"]
                sent_ids.append(req_id)
                if req_id == 1:
                    first_started.set()
                    await release_first.wait()
                    raise WebSocketDisconnect()
                raise AssertionError("queued reply should stop at the closed transport")

        loop = asyncio.get_running_loop()
        lanes = ws_mod._WSDispatchLanes("concurrent-peer")
        lanes.transport = ws_mod.WSTransport(Socket(), loop, peer="concurrent-peer")

        async def reply(req_id, method):
            with pytest.raises(ws_mod._SendFailed):
                await lanes.reply(
                    {"jsonrpc": "2.0", "id": req_id, "result": {}},
                    "send_failed_after_response",
                    "ws response send failed peer=%s id=%s method=%s",
                    "concurrent-peer", req_id, method, method=method,
                )

        first = asyncio.create_task(reply(1, first_method))
        await asyncio.wait_for(first_started.wait(), 2)
        queued = asyncio.create_task(reply(2, queued_method))
        # The second caller is now waiting on the lock held by the first send.
        await asyncio.sleep(0)
        assert not queued.done()
        release_first.set()
        await asyncio.wait_for(asyncio.gather(first, queued), 2)
        assert sent_ids == [1]
        assert lanes.send_failures == 2

    asyncio.run(scenario())
    records = [r for r in caplog.records if r.name == ws_mod.__name__]
    quiet = [r.getMessage() for r in records if "peer gone before reply" in r.getMessage()]
    assert len(quiet) == 1 and f"method={first_method}" in quiet[0]
    warnings = [r.getMessage() for r in records if r.levelno >= logging.WARNING]
    assert any(f"id=2 method={queued_method}" in message for message in warnings)
    assert not any(f"id=1 method={first_method}" in message for message in warnings)


@pytest.mark.parametrize("code", [1002, 1011])
def test_empty_protocol_or_server_close_warns(monkeypatch, caplog, code):
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    _disconnect_before_reply(monkeypatch, method="client.hello", failure=WebSocketDisconnect(code=code))
    warnings = [r.getMessage() for r in caplog.records if r.name == ws_mod.__name__ and r.levelno >= logging.WARNING]
    assert any("ws response send failed" in message for message in warnings)
    assert "peer gone before reply" not in caplog.text
