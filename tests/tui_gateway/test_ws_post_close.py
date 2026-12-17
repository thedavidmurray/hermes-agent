"""A transport send failure wakes the reader and retires queued polls without hiding in-flight writes."""
import asyncio
import json
import logging

import pytest
from starlette.websockets import WebSocketDisconnect

from tui_gateway import server
from tui_gateway import ws as ws_mod


@pytest.mark.asyncio
async def test_background_send_failure_wakes_reader_and_skips_queued_receipt(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=ws_mod.__name__)
    entered = asyncio.Event()
    reader_left = asyncio.Event()
    release = asyncio.Event()
    calls = []
    transports = []

    class Socket:
        def __init__(self):
            self.inbound = asyncio.Queue()

        async def accept(self):
            pass

        async def receive_text(self):
            return json.dumps(await self.inbound.get())

        async def send_text(self, line):
            frame = json.loads(line)
            if frame.get("params", {}).get("type") == "gateway.ready":
                return
            raise WebSocketDisconnect()

        async def close(self, code=1000):
            pass

    async def dispatch(_authority, req, method, _transport):
        calls.append(method)
        if method == "worker.persist":
            entered.set()
            await release.wait()
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(ws_mod, "_note_dashboard_client_activity", lambda **_kw: None)
    monkeypatch.setattr(server, "resolve_skin_snapshot", lambda: ({}, "etag", ("sig",)))
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_release_wake_for_transport", lambda *_: None)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda *_, **__: (0, 0))
    monkeypatch.setattr(server, "register_live_transport", lambda transport: transports.append(transport))
    monkeypatch.setattr(server, "unregister_live_transport", lambda *_: None)
    original_left = ws_mod._WSDispatchLanes._client_left

    def client_left(lanes):
        original_left(lanes)
        reader_left.set()

    monkeypatch.setattr(ws_mod._WSDispatchLanes, "_client_left", client_left)

    sock = Socket()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for _ in range(100):
            if transports:
                break
            await asyncio.sleep(.01)
        assert transports
        transport = transports[0]
        sock.inbound.put_nowait({"id": 1, "method": "worker.persist"})
        await asyncio.wait_for(entered.wait(), 2)
        sock.inbound.put_nowait({"id": 2, "method": "prompt.receipt"})
        await asyncio.sleep(.05)
        assert not task.done()
        # Another producer fails a send while the durable write remains in flight.
        assert not await transport._safe_send_many([json.dumps({"jsonrpc": "2.0", "id": 9})])
        # The reader must wake BEFORE the in-flight durable write is released.
        await asyncio.wait_for(reader_left.wait(), .5)
        release.set()
        await asyncio.wait_for(task, 2)
        assert calls == ["worker.persist"]
        warnings = [r.getMessage() for r in caplog.records if r.name == ws_mod.__name__ and r.levelno >= logging.WARNING]
        assert any("ws response send failed" in message and "worker.persist" in message for message in warnings)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_client_gone_skips_queued_receipt_but_finishes_durable_write(monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    called = []

    class Socket:
        async def send_text(self, _line):
            pass

    async def dispatch(_authority, req, method, _transport):
        called.append(method)
        if method == "worker.persist":
            entered.set()
            await release.wait()
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    lanes = ws_mod._WSDispatchLanes("peer")
    lanes.transport = ws_mod.WSTransport(Socket(), asyncio.get_running_loop())
    lanes.start()
    try:
        await lanes.queue_request({"id": 1, "method": "worker.persist"})
        await asyncio.wait_for(entered.wait(), 2)
        await lanes.queue_request({"id": 2, "method": "prompt.receipt"})
        lanes._client_left()
        release.set()
        await asyncio.wait_for(lanes.shutdown(), 2)
        assert called == ["worker.persist"]
        assert lanes.send_failures == 0
    finally:
        release.set()
        if lanes.dispatcher and not lanes.dispatcher.done():
            lanes.dispatcher.cancel()
        if lanes.control_dispatcher and not lanes.control_dispatcher.done():
            lanes.control_dispatcher.cancel()
