"""Cron observation must not stall Discord while SQLite waits for a connection.

Tests for native-retirement interleaves (recover list, admission cancel/status,
cancel_or_claimed continuation) to ensure require_serving checks are placed after
offloaded reads.
"""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from gateway import session_cron, session_results, run_runtime
from gateway.session_authority import LiveSession, SessionAuthority, admission_row
from gateway.session_contract import SessionActor
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import RuntimeStoreError
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _mock_authority():
    """A mock authority for testing operation routing."""
    authorized = []
    authority = SimpleNamespace(
        profile_id='p',
        db=object(),
        authorize=lambda actor, ref, capability: authorized.append((ref.session_id, capability)),
        _cron_cancellations={}
    )
    return authority, authorized


def _row_dict(status='started'):
    """A dict-style row matching current admission model."""
    return {
        'admission_id': 'a',
        'target_session_id': 's',
        'principal_id': CRON_PRINCIPAL_ID,
        'status': status,
        'request_id': 'cron:job:fire',
        'outcome': None,
    }


def _wait_for_heartbeat(calls):
    """The blocked read can finish only after the loop services its heartbeat."""
    release = threading.Event()
    calls.append((threading.get_ident(), release))
    assert release.wait(5), 'event loop did not service heartbeat during the read'


async def _observe_with_heartbeat(operation, calls):
    """Prove progress during a blocked read without a host-load timing threshold."""
    loop_thread = threading.get_ident()
    released = []
    stopped = asyncio.Event()

    async def heartbeat():
        while not stopped.is_set():
            await asyncio.sleep(0.01)
            for thread, event in calls:
                if not event.is_set():
                    released.append(thread)
                    event.set()

    ticker = asyncio.create_task(heartbeat())
    try:
        result = await operation()
    finally:
        stopped.set()
        await ticker
    assert calls and all(thread != loop_thread for thread, _ in calls)
    assert len(released) == len(calls)
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize('name', ['status', 'cancel'])
async def test_admission_read_leaves_loop_responsive(monkeypatch, name):
    """Status and cancel read must not stall the Discord loop."""
    authority, authorized = _mock_authority()
    calls = []

    def slow_read(store, admission_id, with_result):
        assert admission_id == 'a'
        _wait_for_heartbeat(calls)
        row = type('Row', (), _row_dict())()
        return row, None

    monkeypatch.setattr(session_cron, '_read_admission', slow_read)
    result = await _observe_with_heartbeat(
        lambda: session_cron.operation(authority, name, {'session_id': 's', 'admission_id': 'a'}), calls)
    assert authorized == [('s', 'session:submit')]
    if name == 'status':
        assert result == {'status': 'started', 'result': None, 'job_flags': {}, 'progress_at': None}
    else:
        assert result == {'ok': True}
        assert authority._cron_cancellations['a'].is_set()


@pytest.mark.asyncio
async def test_terminal_result_read_leaves_loop_responsive(monkeypatch):
    """Reading terminal result must not stall the Discord loop."""
    authority, _ = _mock_authority()
    calls = []

    def slow_read(store, admission_id, with_result):
        assert admission_id == 'a'
        row = type('Row', (), _row_dict('terminal'))()
        if with_result:
            return row, {'result': {'cron_result': [True, 'doc', 'answer', None],
                                     'cron_job_flags': {'_quota_hold_seconds': 60}}}
        return row, None

    monkeypatch.setattr(session_cron, '_read_admission', slow_read)
    result = await _observe_with_heartbeat(
        lambda: session_cron.operation(authority, 'status', {'session_id': 's', 'admission_id': 'a'}), calls)
    assert result == {'status': 'terminal', 'result': [True, 'doc', 'answer', None],
                      'job_flags': {'_quota_hold_seconds': 60}, 'progress_at': None}


@pytest.mark.asyncio
async def test_recover_lookup_leaves_loop_responsive(monkeypatch):
    """Recover list must not stall the Discord loop."""
    authority, _ = _mock_authority()
    calls = []

    class MockStore:
        def list(self, session_id=None, pending_only=False):
            assert session_id and pending_only is False
            _wait_for_heartbeat(calls)
            return []

    def slow_read(store, admission_id, with_result):
        raise AssertionError("Should not be called when list returns empty")

    monkeypatch.setattr(session_cron, '_read_admission', slow_read)

    # Create a mock persistence
    mock_persistence = SimpleNamespace(admissions=MockStore(), sessions={})
    monkeypatch.setattr(session_cron, 'authority_persistence', lambda auth: mock_persistence)

    result = await _observe_with_heartbeat(
        lambda: session_cron.operation(authority, 'recover',
            {'job_id': 'job', 'request_id': 'fire', 'extra_prompt': None}), calls)
    assert result == {'status': 'missing', 'result': None}


@pytest.mark.asyncio
@pytest.mark.parametrize('row_dict', [None])
@pytest.mark.parametrize('name', ['status', 'cancel'])
async def test_unauthorized_admission_still_rejected(monkeypatch, row_dict, name):
    """Permission denial must still work after require_serving check."""
    authority, authorized = _mock_authority()

    def mock_read(store, admission_id, with_result):
        return row_dict

    monkeypatch.setattr(session_cron, '_read_admission', mock_read)
    with pytest.raises(RuntimeStoreError, match='permission_denied'):
        await session_cron.operation(authority, name, {'session_id': 's', 'admission_id': 'a'})
    assert authorized == [('s', 'session:submit')]
    assert not hasattr(authority, '_cron_cancellations') or not authority._cron_cancellations


@pytest.mark.asyncio
async def test_read_error_still_propagates(monkeypatch):
    """Errors during read must propagate, not be hidden by require_serving."""
    authority, _ = _mock_authority()

    def failed_read(store, admission_id, with_result):
        raise RuntimeError('read failed')

    monkeypatch.setattr(session_cron, '_read_admission', failed_read)
    with pytest.raises(RuntimeStoreError, match='runtime_retired'):
        await session_cron.operation(authority, 'status', {'session_id': 's', 'admission_id': 'a'})


# --- Real retirement & deterministic tests ---

@pytest.mark.asyncio
async def test_real_retirement_during_admission_read_refuses_cancel(tmp_path, monkeypatch):
    """A cancel resumed after native retirement must not mutate the retired authority."""
    from tests.gateway.test_profile_retire_stops_turns import _authority as _authority_setup, ACTOR

    agent = type('Agent', (), {'started': asyncio.Event(), 'release': asyncio.Event(), 'stopped': threading.Event(), 'honours_stop': True})()
    db, authority, execute, _returned = _authority_setup(tmp_path, agent)

    # Create an admission to cancel
    seed_result = db.admissions.admit(
        epoch=authority.epoch,
        principal_id='cron-owner',
        session_id='s',
        request_id='cron:job:fire',
        payload={'text': ''}
    )
    row = db.admissions.get(admission_id=seed_result.admission_id)
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def gated(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(10)
        from gateway.session_authority import admission_row
        result_row = admission_row(db.admissions.get(admission_id=kwargs.get('admission_id') or 'dummy'))
        return result_row, None

    monkeypatch.setattr(session_cron, '_read_admission', gated)
    params = {'session_id': 's', 'admission_id': seed_result.admission_id}

    try:
        # Stub gateway run
        import sys, types
        module = types.ModuleType('gateway.run')
        module._AGENT_PENDING_SENTINEL = object()
        monkeypatch.setitem(sys.modules, 'gateway.run', module)

        task = asyncio.create_task(session_cron.operation(authority, 'cancel', params, ACTOR))
        await asyncio.wait_for(entered.wait(), 5)
        # Native retirement: stops authority work and waits for mutations to finish
        await run_runtime._retire_profile_authority(authority, timeout=2)
        release.set()
        with pytest.raises(RuntimeStoreError, match='runtime_retired'):
            await task
        # Retirement sets retired=True; existing cancellation events remain but are ignored.
        assert authority.retired is True
    finally:
        release.set()
        db.close()


@pytest.mark.asyncio
async def test_status_allowed_during_drain(tmp_path, monkeypatch):
    """Status/cancel remain permissible while authority is draining (retiring != retired)."""
    from tests.gateway.test_profile_retire_stops_turns import _authority as _authority_setup, ACTOR
    from tests.fixtures.storage_seed import seed_session
    import threading

    agent = type('Agent', (), {'started': asyncio.Event(), 'release': asyncio.Event(), 'stopped': threading.Event(), 'honours_stop': True})()
    db, authority, _, _returned = _authority_setup(tmp_path, agent)
    seed_session(db, 's', 'cron')
    authority.sessions['s'] = LiveSession(
        SimpleNamespace(platform=None, user_id='cron-owner'), 'route'
    )

    # Create an admission
    seed_result = db.admissions.admit(
        epoch=authority.epoch,
        principal_id='cron-owner',
        session_id='s',
        request_id='cron:job:fire',
        payload={'text': ''}
    )
    row = db.admissions.get(admission_id=seed_result.admission_id)

    # Mark as retiring but not retired
    authority.retiring = True
    # status read
    params = {'session_id': 's', 'admission_id': seed_result.admission_id}
    result = await session_cron.operation(authority, 'status', params, ACTOR)
    assert result['status'] == 'started'
    # cancel
    result = await session_cron.operation(authority, 'cancel', params, ACTOR)
    assert result == {'ok': True}
    assert authority._cron_cancellations.get(seed_result.admission_id, threading.Event()).is_set()
    db.close()