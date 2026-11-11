"""Offline fixture evidence only; never reads the real Kanban database."""
import json
import os
from pathlib import Path
import runpy
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='t_adbc7dcc-fixture-', dir=os.environ['TMPDIR']) as tmp:
    suite = runpy.run_path(str(ROOT / 'tests/hermes_cli/test_kanban_contracts.py'))
    monkeypatch = pytest.MonkeyPatch()
    fixture = suite['board'].__wrapped__(Path(tmp), monkeypatch)
    board = next(fixture)
    conn, tid, pilot = board
    try:
        original = suite['claim'](board)
        pid = suite['propose'](board)
        with pilot.actor('verifier', 'verifier-session', 'synthetic-fixture'):
            pilot.attest(pid, reference='offline-neutral-example')
        packet = pilot.packet(pid)
        suite['decide'](board, pid)
        applied = suite['apply'](board, pid)
        assert suite['apply'](board, pid) == applied
        before_reset = pilot.latest(tid)
        with pilot.actor('owner', 'owner-session', 'synthetic-fixture'):
            reset = pilot.reset(tid, suite['BODY'], expected_revision=before_reset['id'],
                                reference='synthetic-owner-reset', assets=[])
        after_reset = pilot.latest(tid)
        assert pilot.original(tid)['id'] == original['id']
        assert json.loads(after_reset['authorization'])['prior_checks'] == 'waived_not_passed'
        result = {'kind': 'OFFLINE_SYNTHETIC_FIXTURE_NOT_LIVE_INCIDENCE',
                  'source_module': str(Path(suite['cp'].__file__).resolve()),
                  'fresh_critic': 'synthetic declared identity; not an external model review',
                  'original_hash': original['after_hash'],
                  'original_preserved': True,
                  'freeze_point': original['freeze_point'],
                  'revision_kinds': [row[0] for row in conn.execute('SELECT kind FROM contract_revisions ORDER BY id')],
                  'apply_replay_idempotent': True,
                  'owner_reset_prior_checks': 'waived_not_passed',
                  'packet_fields': sorted(packet), 'packet': packet,
                  'metrics': pilot.metrics()}
        assert str(ROOT) in result['source_module']
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        try:
            next(fixture)
        except StopIteration:
            pass
        monkeypatch.undo()
