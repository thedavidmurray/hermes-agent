"""Offline feasibility gate, NOT an implementation of primary_response_budget_seconds.

Real synchronous OpenAI/httpx requests go only to a loopback HTTP fixture. DNS is
held deterministically to expose the pre-socket cancellation window; no external
DNS or inference is used. Green means the LIMITATION was reproduced, not fixed.
"""

import contextlib
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.agent_runtime_helpers import force_close_tcp_sockets
from agent.chat_completion_helpers import _InlineRequest, _StreamingCall
from agent.client_lifecycle import ClientLifecycleMixin, _OPENAI_SLOT
from agent import chat_completion_helpers as cch


class LifecycleScope(ClientLifecycleMixin):
    """Actual cancellation/cache policy; only presentation and construction omitted."""

    def __init__(self, client):
        self.sdk = client
        self.api_mode, self.provider = "chat_completions", "custom"
        self._active_request_abort = None
        self.lock = threading.RLock()
        self.shutdown_counts = []
        self.aborted = threading.Event()
        self._request_slot(_OPENAI_SLOT).update(client=client, in_use=True)

    def _openai_client_lock(self):
        return self.lock

    def _client_log_context(self):
        return "offline synthetic fixture"

    def _touch_activity(self, *args):
        pass

    def _create_request_openai_client(self, *, reason, api_kwargs=None):
        return self.sdk

    def _close_request_openai_client(self, client, *, reason):
        client.close()

    def _force_close_tcp_sockets(self, client):
        count = force_close_tcp_sockets(client)
        self.shutdown_counts.append(count)
        self.aborted.set()
        return count


@pytest.fixture
def upstream():
    state = SimpleNamespace(
        count=0, accepted=threading.Event(), peer_closed=threading.Event(),
        handler_done=threading.Event(), connection=None, mode="healthy", error=None,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                self.rfile.read(int(self.headers["Content-Length"]))
                state.count += 1
                state.connection = self.connection
                if state.mode == "headers":
                    state.accepted.set()
                    self.connection.settimeout(10)
                    if self.connection.recv(1) == b"":
                        state.peer_closed.set()
                    return
                self.send_response(200)
                if state.mode == "sse":
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk = {"id": "offline", "object": "chat.completion.chunk", "created": 0,
                             "model": "offline", "choices": [{"index": 0, "delta": {"content": "a"},
                                                               "finish_reason": None}]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                    state.accepted.set()
                    self.connection.settimeout(10)
                    if self.connection.recv(1) == b"":
                        state.peer_closed.set()
                    return
                body = json.dumps({"id": "offline", "object": "chat.completion", "created": 0,
                                   "model": "offline", "choices": [{"index": 0,
                                   "message": {"role": "assistant", "content": "ok"},
                                   "finish_reason": "stop"}]}).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                state.accepted.set()
            except (OSError, ValueError) as exc:
                state.error = type(exc).__name__
            finally:
                state.handler_done.set()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    state.port = server.server_address[1]
    serving = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), name="deadline-probe-server")
    serving.start()
    try:
        yield state
    finally:
        if state.connection is not None:
            with contextlib.suppress(OSError):
                state.connection.shutdown(socket.SHUT_RDWR)
        server.shutdown()
        server.server_close()
        serving.join(timeout=5)
        assert not serving.is_alive()


def _sdk(port, *, hostname="127.0.0.1", timeout: float = 10.0):
    return OpenAI(api_key="synthetic-offline-only", max_retries=0,
                  base_url=f"http://{hostname}:{port}/v1",
                  http_client=httpx.Client(trust_env=False, timeout=timeout), timeout=timeout)


def _owner(sdk, *, stream=False, call=None):
    state = SimpleNamespace(done=threading.Event(), chunk=threading.Event(),
                            error=None, content=None, closed=False, close_thread=None)

    def run():
        try:
            response = (call() if call is not None else sdk.chat.completions.create(
                model="offline", messages=[{"role": "user", "content": "test"}], stream=stream))
            if stream:
                with response:
                    for chunk in response:
                        state.content = chunk.choices[0].delta.content
                        state.chunk.set()
            else:
                state.content = response.choices[0].message.content
        except Exception as exc:
            state.error = type(exc).__name__
        finally:
            sdk.close()
            state.closed = sdk.is_closed()
            state.close_thread = threading.get_ident()
            state.done.set()

    thread = threading.Thread(target=run, name="deadline-probe-request-owner")
    thread.start()
    state.thread = thread
    return state


def _reap(owner):
    owner.thread.join(timeout=5)
    assert not owner.thread.is_alive(), "fixture must never abandon a request owner"
    assert owner.done.is_set() and owner.closed
    assert owner.close_thread == owner.thread.ident


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "sse-open"])
@pytest.mark.parametrize("reason", ["interrupt", "stale_call_kill"])
def test_presocket_dns_is_not_cancelled_by_timeout_or_abort(upstream, monkeypatch, stream, reason):
    """A 100ms SDK timeout + actual Hermes abort cannot cancel a held resolver.

    The observer waits 2s (not a fragile subsecond completion assertion). Release
    then proves the same original call can reach the wire AFTER cancellation.
    """
    entered, release = threading.Event(), threading.Event()
    original = socket.getaddrinfo

    def held_dns(host, port, *args, **kwargs):
        if host in ("deadline-gate.invalid", b"deadline-gate.invalid"):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("offline fixture release was not signalled")
            return original("127.0.0.1", port, *args, **kwargs)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", held_dns)
    # In this fixture sse-open intentionally returns finite non-SSE JSON: only
    # opening, DNS and request lifecycle matter, not content parsing.
    sdk = _sdk(upstream.port, hostname="deadline-gate.invalid", timeout=0.1)
    agent = LifecycleScope(sdk)
    request = _InlineRequest(agent, {}, 0.1, time.time())
    request.client = sdk
    owner = _owner(sdk, stream=stream)
    try:
        assert entered.wait(5), "request never reached the controlled DNS gate"
        started = time.monotonic()
        request.abort(reason)
        assert request.cancelled if reason == "interrupt" else request.stale
        assert agent.shutdown_counts == [0]
        assert agent._request_slot(_OPENAI_SLOT)["poisoned"] is True
        assert not owner.done.wait(2), "resolver unexpectedly became cancellable"
        observed = time.monotonic() - started
        assert owner.thread.is_alive()
        assert upstream.count == 0
        print(json.dumps({"case": "dns-sse-open" if stream else "dns-nonstream",
                          "sdk_timeout_seconds": 0.1, "observed_after_abort_seconds": round(observed, 3),
                          "abort_reason": reason,
                          "shutdown_sockets": agent.shutdown_counts[0], "owner_alive_at_cutoff": True,
                          "wire_before_release": upstream.count, "fallback_started": False}, sort_keys=True))
    finally:
        release.set()
        _reap(owner)
        request.mark_done()
    assert upstream.count == 1, "original primary dispatches after the abort"
    assert upstream.handler_done.wait(5)
    print(json.dumps({"case": "dns-release", "stream": stream, "wire_after_release": upstream.count,
                      "owner_joined": True, "owner_closed_client": owner.closed}, sort_keys=True))


def test_actual_inline_entrypoint_watchdog_cannot_bound_dns(upstream, monkeypatch):
    """Real direct_api_call + dispatcher + timer + SDK, not a wrapper prototype."""
    entered, release = threading.Event(), threading.Event()
    original = socket.getaddrinfo

    def held_dns(host, port, *args, **kwargs):
        if host in ("deadline-gate.invalid", b"deadline-gate.invalid"):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("offline fixture release was not signalled")
            return original("127.0.0.1", port, *args, **kwargs)
        return original(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", held_dns)
    monkeypatch.setattr(cch, "_resolve_direct_stale_timeout", lambda *args: 0.1)
    # Presentation only: cancellation, dispatcher, hard-timeout construction,
    # OpenAI SDK, httpx and socket cleanup all remain real.
    monkeypatch.setattr(cch, "_report_stale_nonstream_kill", lambda *args, **kw: None)
    monkeypatch.setattr(cch, "_touch_stale_kill_activity", lambda *args: None)
    sdk = _sdk(upstream.port, hostname="deadline-gate.invalid", timeout=0.1)
    agent = LifecycleScope(sdk)

    kwargs = {"model": "offline", "messages": [{"role": "user", "content": "test"}]}
    owner = _owner(sdk, call=lambda: cch.direct_api_call(agent, kwargs))
    try:
        assert entered.wait(5)
        assert agent.aborted.wait(5), "actual stale watchdog never fired"
        assert agent.shutdown_counts == [0]
        assert not owner.done.wait(2)
        assert upstream.count == 0
        print(json.dumps({"case": "actual-direct-api-call", "stale_watchdog_fired": True,
                          "sdk_timeout_seconds": 0.1, "owner_alive_after_2s": owner.thread.is_alive(),
                          "shutdown_sockets": 0, "wire_before_release": upstream.count,
                          "fallback_started": False}, sort_keys=True))
    finally:
        release.set()
        _reap(owner)
    assert upstream.count == 1
    assert owner.error is None and owner.content == "ok"
    assert agent._active_request_abort is None
    assert not any(t.name == "direct-api-activity-hb" and t.is_alive() for t in threading.enumerate())
    print(json.dumps({"case": "actual-direct-api-call-release", "late_primary_accepted": True,
                      "wire_after_release": 1, "owner_joined": True, "heartbeat_stopped": True}, sort_keys=True))


@pytest.mark.parametrize("mode", ["headers", "sse"])
def test_established_socket_abort_reaps_owner_before_any_fallback(upstream, mode):
    """Positive control: shutdown CAN unwind established HTTP/SSE socket reads."""
    upstream.mode = mode
    sdk = _sdk(upstream.port)
    owner = _owner(sdk, stream=mode == "sse")
    try:
        assert upstream.accepted.wait(5)
        if mode == "sse":
            assert owner.chunk.wait(5)
            assert owner.content == "a"
        shutdown_count = force_close_tcp_sockets(sdk)
        assert shutdown_count >= 1
        _reap(owner)
        assert upstream.peer_closed.wait(5), "server must observe real socket shutdown"
        assert upstream.count == 1
        if mode == "headers":
            assert owner.error is not None
        # HTTP/1.0 SSE shutdown can look like a clean EOF to the raw SDK. An
        # error is NOT required to prove transport closure; runtime delivery
        # semantics must separately reject missing finish_reason/[DONE].
        print(json.dumps({"case": mode, "shutdown_sockets": shutdown_count, "wire_count": upstream.count,
                          "owner_joined": True, "peer_closed": True, "error": owner.error,
                          "partial_text": owner.content, "fallback_started": False}, sort_keys=True))
    finally:
        if owner.thread.is_alive() and upstream.connection is not None:
            with contextlib.suppress(OSError):
                upstream.connection.shutdown(socket.SHUT_RDWR)
        _reap(owner)


def test_existing_stream_abandon_signal_does_not_prove_worker_termination():
    """Current monitor can mark done while its blocked worker remains alive.

    This directly executes the installed monitor's kill bookkeeping, not the
    whole conversation loop. The fixture always releases and joins its worker.
    """
    release = threading.Event()
    worker = threading.Thread(target=lambda: release.wait(10), name="deadline-probe-held-worker")
    agent = SimpleNamespace(model="offline", provider="custom", base_url="http://127.0.0.1", api_mode="chat_completions")
    call = _StreamingCall(agent, {"model": "offline"}, None)
    call.worker = worker
    call._call_done = threading.Event()
    call._visible_text_delivered = lambda: False
    call._start_stream_attempt()
    worker.start()
    try:
        assert call._note_attempt_kill(1, "stale") is False
        assert call._note_attempt_kill(2, "stale") is False
        assert call._note_attempt_kill(3, "stale") is True
        assert call._call_done.is_set()
        assert worker.is_alive(), "done is not an owner-thread join receipt"
        assert call._abandon_error is not None
        print(json.dumps({"case": "existing-monitor-abandon", "done_signalled": True,
                          "owner_alive": worker.is_alive(), "fallback_started": False}, sort_keys=True))
    finally:
        release.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
