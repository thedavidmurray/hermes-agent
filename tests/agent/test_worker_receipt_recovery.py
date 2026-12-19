"""A worker whose owner stalls past the receipt wait resends the same journal entry instead of failing.

A stalled gateway event loop can leave one ``worker.persist`` unanswered for longer than the worker's
receipt wait. The owner's receipts are exact-retry per (execution, sequence, digest), so the store
redials and resends that entry while ``RECEIPT_RECOVERY_S`` has room for another attempt as slow as the
slowest so far. When the window runs out the entry is still pending and the next write re-probes it
rather than staying sticky: the same exact-retry receipt resolves it once the owner recovers, and the
journal is ordered so nothing is overtaken (#147839). A guard refusal is re-probed the same way (#139029)."""

import json
import ssl
import threading
from types import SimpleNamespace

import pytest

import agent.runtime_session_store as session_store
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPC, WorkerReceiptTimeout

SCOPE = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}


@pytest.fixture
def stalling_owner(monkeypatch):
    """A real loopback owner behind real ``WorkerRPC``: it commits the first request it reads but never
    replies (like a frozen loop), and answers a resend with the receipt it already stored."""
    from websockets.sync.server import serve
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery

    state = SimpleNamespace(connections=0, committed=[], receipts={}, swallow=1)

    def handler(ws):
        state.connections += 1
        for raw in ws:
            request = json.loads(raw)
            sequence = request['params']['sequence']
            if sequence not in state.receipts:
                state.committed.append(sequence)
                state.receipts[sequence] = {'count': 1, 'annotations': [{}], 'value': True}
            if state.swallow:
                state.swallow -= 1
                continue
            ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': state.receipts[sequence]}))

    with serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1']) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}', control_home=None)
        monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                            lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
        monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
        monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, endpoint, purpose: 'ticket')
        receive = session_store._OwnerLink.receive
        monkeypatch.setattr(session_store._OwnerLink, 'receive', lambda link, timeout: receive(link, min(timeout, 2.0)))
        try:
            yield state
        finally:
            server.shutdown()


def test_a_stalled_save_is_resent_and_the_turn_keeps_saving(stalling_owner, tmp_path):
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}]) == 1
        assert store.refresh_session_turn_lease('s', 'holder') is True
        assert store.failure is None
        # One commit per entry: the resend resolved the first send's receipt on a new connection.
        assert (stalling_owner.connections, stalling_owner.committed) == (2, [1, 2])
    finally:
        store.close()
        rpc.close()


def _owner_unavailable():
    return session_store.WorkerOwnerUnavailable('owner_unavailable')


def _receipt_timeout():
    return session_store.WorkerReceiptTimeout('worker_receipt_timeout')


# ``wait`` is what one unanswered attempt costs on the fake clock: 20 s, and 75 s, the receive wait
# ``_worker_rpc_patience_s`` gives on main (a real attempt adds its dial). After the first, no attempt
# starts unless the window still has room for one as slow as the slowest so far.
@pytest.mark.parametrize('after_timeout, wait, cost, sends, elapsed', [
    # Silent for the whole window: the ninth 20 s attempt reaches it; with 75 s attempts a third would
    # end at 225 s, so the failure stands after the second, at 150 s.
    (_receipt_timeout, 20.0, 20.0, 9, 180.0),
    (_receipt_timeout, 75.0, 75.0, 2, 150.0),
    # Redials refused or failing once the owner went silent: each pauses 1 s and the same entry is resent,
    # until the window has less room left than the slowest attempt took; then the last failure stands.
    (ConnectionRefusedError, 20.0, 0.0, 142, 161.0),
    (_owner_unavailable, 20.0, 0.0, 142, 161.0),
    (ConnectionRefusedError, 75.0, 0.0, 32, 106.0),
    (FileNotFoundError, 20.0, 0.0, 142, 161.0),
    # An owner answer (here the same text discovery uses) and a local failure end the resends at once.
    (lambda: WorkerPersistenceError('owner_unavailable'), 20.0, 0.0, 2, 20.0),
    (PermissionError, 20.0, 0.0, 2, 20.0),
    (lambda: ssl.SSLError('tls'), 20.0, 0.0, 2, 20.0),
])
def test_resends_stop_at_the_window_or_the_owners_answer(tmp_path, monkeypatch, after_timeout, wait, cost,
                                                         sends, elapsed):
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        if len(calls) == 1:
            clock.now += wait
            raise _receipt_timeout()
        clock.now += cost
        raise after_timeout()

    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        with pytest.raises(type(after_timeout())):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}])
        assert (calls, clock.now - 1000.0) == ([1] * sends, elapsed)
        assert store.failure == str(after_timeout())
        assert len(store.journal['pending']) == 1  # kept for the next explicit retry or adoption
        if isinstance(after_timeout(), WorkerReceiptTimeout):
            # A receipt timeout is re-probed on the next write, and while the owner is still
            # silent that re-probe is one attempt; the entry stays pending.
            before = len(calls)
            with pytest.raises(WorkerPersistenceError):
                store.append_messages_batch('s', [{'role': 'user', 'content': 'later'}])
            # One probe attempt, not a second recovery window: the write fails fast while
            # the owner is still silent and the next write probes again.
            assert len(calls) == before + 1
            assert len(store.journal['pending']) == 1
        else:
            with pytest.raises(WorkerPersistenceError):
                store.append_messages_batch('s', [{'role': 'user', 'content': 'later'}])  # still sticky
            assert len(calls) == sends
    finally:
        store._outbox_owner.close()


def test_a_receipt_timeout_is_reprobed_on_the_next_write_and_replays_the_journal(tmp_path, monkeypatch):
    """After the resend window expires, the next write replays the oldest pending entry before
    appending the new one; the owner's exact-retry receipt makes the replay safe."""
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))

    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        if len(calls) <= 9:  # the 180 s window, one 20 s attempt each
            clock.now += 20.0
            raise _receipt_timeout()
        # The owner recovered: the replay gets the receipt for the entry it already committed.
        return {'count': 1, 'annotations': [{}], 'value': True}

    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        # A receipt timeout after the window is the raw WorkerReceiptTimeout (a TimeoutError),
        # not wrapped in WorkerPersistenceError; the journal still holds the entry.
        with pytest.raises(WorkerReceiptTimeout):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'first'}])
        assert store.failure == 'worker_receipt_timeout'
        assert [entry['sequence'] for entry in store.journal['pending']] == [1]

        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'second'}]) == 1

        # seq 1 is replayed before seq 2; the old entry is not written twice.
        assert calls == [1] * 9 + [1, 2]
        # The probe is one attempt, so it did not spend a second recovery window (180 s) on
        # an owner that was still down when the write started.
        assert clock.now == 1180.0
        assert store.failure is None
        assert store.journal['pending'] == []
        assert store.journal['next_sequence'] == 3
    finally:
        store._outbox_owner.close()
