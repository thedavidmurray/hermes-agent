"""CA loading must not stall the multiplexed gateway; pools stay loop-local."""
import asyncio
import ssl
import threading
from unittest.mock import AsyncMock

import httpx
import pytest

from gateway.config import PlatformConfig
from plugins.platforms.photon import adapter as photon


@pytest.fixture
def instrumented_adapter(monkeypatch):
    monkeypatch.setattr(photon, "load_project_credentials", lambda: ("project", "secret"))
    adapter = photon.PhotonAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._project_id, adapter._project_secret = "project", "secret"
    adapter._autostart_sidecar = False
    for name in ("_inbound_loop", "_monitor_sidecar_health", "_stop_sidecar"):
        monkeypatch.setattr(adapter, name, AsyncMock())
    monkeypatch.setattr(adapter, "_wire_plugin_handlers", lambda _: None)
    real_ssl = ssl.create_default_context
    real_client = httpx.AsyncClient
    ssl_threads, clients, requests = [], [], []

    def context(*args, **kwargs):
        ssl_threads.append(threading.get_ident())
        return real_ssl(*args, **kwargs)

    def respond(request):
        requests.append((threading.get_ident(), request))
        return httpx.Response(200, json={"ok": True, "stream": {"ok": True}})

    def client(*args, **kwargs):
        assert kwargs == {"timeout": 30.0, "trust_env": False}
        result = real_client(*args, **kwargs)
        # Retain the real transport/SSL construction above; only network I/O is mocked.
        result._transport = httpx.MockTransport(respond)
        clients.append(result)
        return result

    monkeypatch.setattr(ssl, "create_default_context", context)
    monkeypatch.setattr(photon.httpx, "AsyncClient", client)
    return adapter, ssl_threads, clients, requests


@pytest.mark.asyncio
async def test_connect_prewarms_offloop_and_health_calls_reuse_client(instrumented_adapter):
    adapter, ssl_threads, clients, requests = instrumented_adapter
    loop_thread = threading.get_ident()
    assert await adapter.connect()
    try:
        assert ssl_threads and loop_thread not in ssl_threads
        initial_ssl_calls = list(ssl_threads)
        first = adapter._http_client
        for _ in range(2):
            assert (await adapter._sidecar_call("/healthz", {}))["ok"]
        assert clients == [first]
        assert ssl_threads == initial_ssl_calls
        for thread, request in requests:
            assert thread == loop_thread
            assert request.url.path == "/healthz"
            assert request.method == "POST"
            assert request.content == b"{}"
            assert request.headers["X-Hermes-Sidecar-Token"] == adapter._sidecar_token
            assert request.extensions["timeout"] == dict(connect=30.0, read=30.0, write=30.0, pool=30.0)
    finally:
        await adapter.disconnect()
    assert first.is_closed
    assert adapter._http_client is None


@pytest.mark.asyncio
async def test_foreign_loop_uses_disposable_offloop_client(instrumented_adapter):
    adapter, ssl_threads, clients, requests = instrumented_adapter
    owner_thread = threading.get_ident()
    assert await adapter.connect()
    assert ssl_threads and owner_thread not in ssl_threads
    ssl_threads.clear()  # A pool worker may subsequently host the foreign loop.
    try:
        async def foreign_call():
            foreign_thread = threading.get_ident()
            result = await adapter._sidecar_call("/healthz", {})
            return foreign_thread, result

        foreign_thread, result = await asyncio.to_thread(lambda: asyncio.run(foreign_call()))
        assert result["ok"]
        assert foreign_thread != owner_thread
        assert len(clients) == 2
        assert clients[1].is_closed
        assert not clients[0].is_closed
        assert ssl_threads and not {owner_thread, foreign_thread}.intersection(ssl_threads)
        assert requests[0][0] == foreign_thread
        await adapter._sidecar_call("/healthz", {})
        assert len(clients) == 2
    finally:
        await adapter.disconnect()
