"""Cold tools.show keeps the not-yet-built session's full credential scope."""
import json
import os
import subprocess
import sys
from pathlib import Path


def test_trader_tools_show_uses_session_secret_scope(tmp_path):
    overlay = Path(__file__).resolve().parents[2]
    # Sparse candidate checkout reuses untouched modules from the pinned installed base.
    # In a complete checkout after integration the overlay and source are the same repo.
    source = Path(os.environ.get('HERMES_TEST_SOURCE_REPO', overlay)).resolve()
    replay = Path(__file__).with_name('tools_show_profile_scope_replay.py')
    proc = subprocess.run(
        [sys.executable, '-IB', str(replay), str(source), str(overlay)],
        env={'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'TMPDIR': str(tmp_path),
             'HERMES_DISABLE_LAZY_INSTALLS': '1', 'PYTHONDONTWRITEBYTECODE': '1'},
        capture_output=True, text=True, timeout=55,
    )
    assert proc.returncode == 0, proc.stdout + '\n' + proc.stderr
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    cases = {row['case']: row for row in rows if 'case' in row}
    assert set(cases) == {'cold_unbound', 'warm_unbound', 'cold_bound', 'warm_bound'}
    assert not cases['warm_bound']['events']
    assert cases['cold_unbound']['vision']
    assert cases['cold_bound']['vision']
    for name in ('cold_unbound', 'cold_bound'):
        events = cases[name]['events']
        checks = [event for event in events if isinstance(event, dict)]
        assert checks and all(event['off_thread'] and event['home'] == 'worker'
                              and event['scope_match'] and event['key_match']
                              and not event['placeholder'] for event in checks)
        assert 'placeholder_warning' not in events
