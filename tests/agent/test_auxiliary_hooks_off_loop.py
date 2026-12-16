"""Async auxiliary pre/post hook dispatch must not block the gateway event loop (2026-12-15 RCA).

``plugins_dispatch`` runs a bounded hook callback on its own worker but waits for it with a
``threading.Event.wait(timeout)`` on the CALLING thread. ``arun_with_aux_hooks`` called that
dispatcher inline on the event loop, so an inbound vision call parked the whole gateway in
``done.wait`` (incident inc-v2-f567b8b654d5b5d2-83211: 17 heartbeat stacks under
``finish_aux_call_hooks``). These tests drive the real ``PluginManager`` dispatcher through
``PluginContext.register_hook`` — no mocked dispatch wrapper — and assert:

* a concurrent asyncio ticker keeps advancing while a pre and a post callback are blocked,
* the negative control (the same dispatch inline on the loop) really does stall it,
* the sync API keeps its blocking-on-caller contract and callback threading,
* concurrent distinct calls keep their own ``api_request_id`` and both get a post event,
* cancellation/errors still reach the post hook and land,
* a stalled callback is still bounded (timeout + suppression) and never blocks the loop.
"""

import asyncio
import itertools
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import auxiliary_hooks
from agent.auxiliary_hooks import arun_with_aux_hooks, run_with_aux_hooks
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def plugin_manager(monkeypatch):
    mgr = PluginManager()
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    monkeypatch.setattr(plugins_mod, "_resolve_hook_callback_timeout", lambda: 10.0)
    return mgr


@pytest.fixture
def manager(plugin_manager):
    return PluginContext(PluginManifest(name="aux-observer", source="user"), plugin_manager)


def _response(text="ok"):
    return SimpleNamespace(
        model="mock-model",
        choices=[SimpleNamespace(
            message=SimpleNamespace(role="assistant", content=text, tool_calls=None),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2),
    )


async def _respond(text="ok"):
    return _response(text)


def _aux_kwargs(api_request_id="aux-1", aux_task="vision"):
    client = MagicMock()
    client.base_url = "https://openrouter.ai/api/v1"
    return dict(
        aux_task=aux_task,
        metadata={"auxiliary_task": aux_task, "api_request_id": api_request_id},
        client=client,
        kwargs={"messages": [{"role": "user", "content": "describe this image"}]},
        provider="openrouter",
        model="mock-model",
        api_mode="",
    )


def _warm_up(manager):
    """Pay the one-time plugin/import cost of the first dispatch outside the measured window.

    A fresh ``PluginManager`` resolves hook machinery lazily; that first-call cost is not the
    boundary under test (in a live gateway plugins are discovered long before an aux call).
    """
    manager.register_hook("pre_auxiliary_call", lambda **_kw: None)
    manager.register_hook("post_auxiliary_call", lambda **_kw: None)
    run_with_aux_hooks(lambda: _response(), **_aux_kwargs("warmup"))


class _LoopWatch:
    """Samples (wall time, ticker ticks) from its own OS thread.

    The main coroutine cannot measure a loop stall while the loop is stalled, so the samples are
    taken outside it: a run of samples whose tick count does not change while wall time advances
    is a stalled window.
    """

    def __init__(self, ticker, interval=0.02):
        self.ticker = ticker
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, name="loop-watch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join(2)

    def _run(self):
        while not self._stop.wait(self.interval):
            self.samples.append((time.monotonic(), self.ticker.ticks))

    def stalled_windows(self, floor=0.15):
        """Durations (s) over which the ticker made no progress at all."""
        windows: list[float] = []
        run_start = last_t = last_ticks = None
        for t, ticks in self.samples:
            if last_ticks is None or ticks != last_ticks:
                if run_start is not None and last_t - run_start >= floor:
                    windows.append(round(last_t - run_start, 3))
                run_start = t
            last_t, last_ticks = t, ticks
        if run_start is not None and last_t - run_start >= floor:
            windows.append(round(last_t - run_start, 3))
        return windows


class _Ticker:
    """A concurrent control task: proves the loop is still scheduling while a hook is blocked."""

    def __init__(self, interval=0.01):
        self.interval = interval
        self.ticks = 0
        self._stop = None
        self._task = None

    async def __aenter__(self):
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run())
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *_exc):
        self._stop.set()
        await self._task

    async def _run(self):
        while not self._stop.is_set():
            self.ticks += 1
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval)
            except TimeoutError:
                continue

    async def wait_ticks(self, count, timeout=5.0):
        """Wait until *count* further ticks happened, or fail if the loop cannot run them."""
        target = self.ticks + count
        deadline = time.monotonic() + timeout
        while self.ticks < target:
            if time.monotonic() > deadline:
                raise AssertionError(f"event loop made no progress ({self.ticks} ticks, wanted {target})")
            await asyncio.sleep(0.005)


# --------------------------------------------------------------------------- loop boundary


def test_blocked_pre_hook_does_not_stall_the_event_loop(manager):
    entered, release = threading.Event(), threading.Event()
    fired = []

    def slow_pre(**kw):
        fired.append(("pre", kw["api_request_id"], threading.current_thread().name))
        entered.set()
        release.wait(10)

    _warm_up(manager)
    manager.register_hook("pre_auxiliary_call", slow_pre)

    async def main():
        async with _Ticker() as ticker:
            watch = _LoopWatch(ticker)
            with watch:
                task = asyncio.create_task(arun_with_aux_hooks(_respond, **_aux_kwargs("aux-pre")))
                assert await asyncio.to_thread(entered.wait, 5), "pre hook never started"
                await ticker.wait_ticks(20)
                release.set()
                response = await task
        return watch.stalled_windows(), response

    stalled, response = asyncio.run(main())

    assert response.model == "mock-model"
    assert stalled == [], f"event loop stalled while the pre hook was blocked: {stalled}s"
    assert fired and fired[0][0] == "pre" and fired[0][1] == "aux-pre"
    assert fired[0][2] != threading.current_thread().name, "callback should run on the bounded worker"


def test_blocked_post_hook_does_not_stall_the_event_loop(manager):
    entered, release = threading.Event(), threading.Event()
    order = []

    def slow_post(**kw):
        order.append(("post", kw["api_request_id"]))
        entered.set()
        release.wait(10)

    async def provider():
        order.append(("call", None))
        return _response()

    _warm_up(manager)
    manager.register_hook("post_auxiliary_call", slow_post)

    async def main():
        async with _Ticker() as ticker:
            watch = _LoopWatch(ticker)
            with watch:
                task = asyncio.create_task(arun_with_aux_hooks(provider, **_aux_kwargs("aux-post")))
                assert await asyncio.to_thread(entered.wait, 5), "post hook never started"
                await ticker.wait_ticks(20)
                release.set()
                await task
        return watch.stalled_windows()

    stalled = asyncio.run(main())

    assert stalled == [], f"event loop stalled while the post hook was blocked: {stalled}s"
    assert order == [("call", None), ("post", "aux-post")], "post must fire after the provider returned"


def test_negative_control_sync_dispatch_inline_on_the_loop_stalls_it(manager):
    """Baseline: the pre-fix code path — the sync dispatcher entered on the loop itself."""
    release = threading.Event()  # set at teardown: the subscriber must stay slow for this call

    def slow_pre(**_kw):
        release.wait(0.3)

    _warm_up(manager)
    manager.register_hook("pre_auxiliary_call", slow_pre)

    async def main():
        async with _Ticker() as ticker:
            await ticker.wait_ticks(5)
            before = ticker.ticks
            started = time.monotonic()
            run_with_aux_hooks(lambda: _response(), **_aux_kwargs("aux-baseline"))
            elapsed = time.monotonic() - started
            stalled_ticks = ticker.ticks - before
        return elapsed, stalled_ticks

    try:
        elapsed, stalled_ticks = asyncio.run(main())
    finally:
        release.set()

    assert elapsed >= 0.25, "control did not actually block"
    assert stalled_ticks <= 1, f"expected the baseline to stall the loop, ticker advanced {stalled_ticks}"


# --------------------------------------------------------------------------- preserved sync API


def test_sync_api_still_blocks_the_calling_thread_and_uses_a_bounded_worker(manager):
    seen = []
    threads = []

    def pre(**kw):
        threads.append(threading.current_thread())
        seen.append(("pre", kw["api_request_id"]))

    def post(**kw):
        threads.append(threading.current_thread())
        seen.append(("post", kw["api_request_id"]))

    manager.register_hook("pre_auxiliary_call", pre)
    manager.register_hook("post_auxiliary_call", post)

    response = run_with_aux_hooks(lambda: _response(), **_aux_kwargs("aux-sync"))

    assert response.model == "mock-model"
    assert [name for name, _ in seen] == ["pre", "post"]
    assert all(t is not threading.current_thread() for t in threads)
    assert {t.name for t in threads} != {""}


def test_raising_async_subscriber_does_not_break_the_call(manager):
    def boom(**_kw):
        raise RuntimeError("observer exploded")

    manager.register_hook("pre_auxiliary_call", boom)
    manager.register_hook("post_auxiliary_call", boom)

    response = asyncio.run(arun_with_aux_hooks(_respond, **_aux_kwargs("aux-boom")))

    assert response.model == "mock-model"


# --------------------------------------------------------------------------- identity / ledger


def test_concurrent_distinct_calls_keep_their_own_identity(manager, monkeypatch):
    counter = itertools.count()
    monkeypatch.setattr(
        auxiliary_hooks, "_parent_turn_identity",
        lambda: {"session_id": "s", "task_id": "t", "turn_id": f"turn-{next(counter)}", "platform": "discord"},
    )
    seen = []
    manager.register_hook("pre_auxiliary_call",
                          lambda **kw: seen.append(("pre", kw["api_request_id"], kw["turn_id"])))
    manager.register_hook("post_auxiliary_call",
                          lambda **kw: seen.append(("post", kw["api_request_id"], kw["turn_id"])))

    async def main():
        return await asyncio.gather(
            arun_with_aux_hooks(lambda: _respond("a"), **_aux_kwargs("aux-a", "vision")),
            arun_with_aux_hooks(lambda: _respond("b"), **_aux_kwargs("aux-b", "compression")),
        )

    first, second = asyncio.run(main())

    assert {first.choices[0].message.content, second.choices[0].message.content} == {"a", "b"}
    pres = [row for row in seen if row[0] == "pre"]
    posts = [row for row in seen if row[0] == "post"]
    assert len(pres) == 2 and len(posts) == 2, f"ledger incomplete: {seen}"
    assert {row[1] for row in pres} == {"aux-a", "aux-b"} == {row[1] for row in posts}
    assert len({row[2] for row in pres}) == 2, "distinct requests must not share a turn identity"


def test_provider_error_reaches_the_post_hook_and_is_raised(manager):
    seen = []
    manager.register_hook("post_auxiliary_call", lambda **kw: seen.append(kw))

    async def boom():
        raise RuntimeError("provider down")

    with pytest.raises(RuntimeError, match="provider down"):
        asyncio.run(arun_with_aux_hooks(boom, **_aux_kwargs("aux-err")))

    assert seen and seen[0]["error_type"] == "RuntimeError"
    assert "provider down" in seen[0]["error"]
    assert seen[0]["api_request_id"] == "aux-err"


def test_cancelled_provider_call_still_reports_post_hook(manager):
    provider_entered = threading.Event()
    seen = []
    manager.register_hook("post_auxiliary_call", lambda **kw: seen.append(kw))

    async def hanging_provider():
        provider_entered.set()
        await asyncio.Event().wait()  # never set: the call is cancelled before it returns

    async def main():
        task = asyncio.create_task(arun_with_aux_hooks(hanging_provider, **_aux_kwargs("aux-cancel-provider")))
        assert await asyncio.to_thread(provider_entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())

    assert len(seen) == 1, f"post_auxiliary_call lost on cancellation: {seen}"
    assert seen[0]["error_type"] == "CancelledError"
    assert seen[0]["api_request_id"] == "aux-cancel-provider"


def test_observer_started_before_a_cancel_still_finishes_and_lands(manager):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    seen = []

    def slow_post(**kw):
        entered.set()
        release.wait(10)
        seen.append(kw)
        finished.set()

    manager.register_hook("post_auxiliary_call", slow_post)

    async def main():
        task = asyncio.create_task(arun_with_aux_hooks(_respond, **_aux_kwargs("aux-cancel")))
        assert await asyncio.to_thread(entered.wait, 5), "post hook never started"
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(finished.wait, 5), "post hook did not finish after cancellation"

    asyncio.run(main())

    assert len(seen) == 1 and seen[0]["api_request_id"] == "aux-cancel"
    # The provider had already returned, so the observer's payload is the success one.
    assert seen[0]["error_type"] is None and seen[0]["finish_reason"] == "stop"


# --------------------------------------------------------------------------- bounded / stalled


def test_stalled_callback_is_bounded_and_still_never_blocks_the_loop(manager, plugin_manager, monkeypatch):
    monkeypatch.setattr(plugins_mod, "_resolve_hook_callback_timeout", lambda: 0.4)
    entered, release = threading.Event(), threading.Event()
    entered_ids = []

    def stuck(**kw):
        entered_ids.append(kw["api_request_id"])
        entered.set()
        release.wait(20)

    _warm_up(manager)
    manager.register_hook("post_auxiliary_call", stuck)

    async def main():
        async with _Ticker() as ticker:
            watch = _LoopWatch(ticker)
            with watch:
                started = time.monotonic()
                first = await arun_with_aux_hooks(_respond, **_aux_kwargs("aux-stall-1"))
                elapsed = time.monotonic() - started
                assert await asyncio.to_thread(entered.wait, 5), "post hook never started"
                second = await arun_with_aux_hooks(_respond, **_aux_kwargs("aux-stall-2"))
        return first, second, elapsed, watch.stalled_windows()

    try:
        first, second, elapsed, stalled = asyncio.run(main())
    finally:
        release.set()

    assert first.model == second.model == "mock-model", "a stalled observer must not fail the call"
    assert 0.3 <= elapsed < 5, f"callback timeout was not honoured (elapsed {elapsed:.2f}s)"
    assert stalled == [], f"event loop stalled during the bounded wait: {stalled}s"
    assert entered_ids == ["aux-stall-1"], f"suppressed duplicate entered the callback: {entered_ids}"
    assert plugin_manager._hook_abandoned, "the timed-out worker was not recorded as abandoned"


def test_a_pool_of_stalled_peers_never_stalls_the_loop(manager, monkeypatch):
    """Six concurrently stalled observers: every wait is bounded, the loop never stalls.

    The blocked dispatcher wait runs on a helper thread per call, so sustained subscriber
    misbehaviour costs helper threads and one callback timeout — never the gateway's loop.
    """
    monkeypatch.setattr(plugins_mod, "_resolve_hook_callback_timeout", lambda: 0.3)
    release = threading.Event()
    entered_ids = []
    lock = threading.Lock()

    def stuck(**kw):
        with lock:
            entered_ids.append(kw["api_request_id"])
        release.wait(10)

    _warm_up(manager)
    manager.register_hook("post_auxiliary_call", stuck)

    async def main():
        async with _Ticker() as ticker:
            watch = _LoopWatch(ticker)
            with watch:
                results = await asyncio.gather(*[
                    arun_with_aux_hooks(_respond, **_aux_kwargs(f"aux-par-{i}")) for i in range(6)
                ])
        return results, watch.stalled_windows()

    try:
        results, stalled = asyncio.run(main())
    finally:
        release.set()

    assert [r.model for r in results] == ["mock-model"] * 6
    # The dispatcher's per-callback gate admits ONE worker for a hung subscriber and suppresses
    # the rest until it finishes: six concurrent calls cost one blocked helper thread, and every
    # call still returns its own response (no cross-talk, no lost call).
    assert len(entered_ids) == 1, (
        f"a hung subscriber should hold exactly one worker, got {entered_ids}")
    assert stalled == [], f"event loop stalled with concurrent stalled peers: {stalled}s"
