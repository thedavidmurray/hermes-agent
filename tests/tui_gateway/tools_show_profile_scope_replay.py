"""Disposable RPC discovery regression: run with env -i, HERMES_DISABLE_LAZY_INSTALLS=1, repo venv/bin/python -IB.

No live profiles/credentials and no network. An entry is synthetic; only the worker owns a key.
"""
import json
import logging
import os
import secrets
import signal
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

signal.alarm(45)
repo = Path(sys.argv[1]).resolve()
overlay = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
sys.path[:0] = [str(p) for p in (overlay, repo) if p is not None]
assert os.environ['HERMES_DISABLE_LAZY_INSTALLS'] == '1'
def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen', 'os.system'):
        raise PermissionError('offline synthetic probe')
sys.addaudithook(offline)
with tempfile.TemporaryDirectory(prefix='trader-discovery-') as td:
    root = Path(td) / 'hermes'
    worker = root / 'profiles' / 'trader'
    for home in (root, worker):
        home.mkdir(parents=True)
        (home / 'config.yaml').write_text("""model: {provider: 'custom:runtime-local', default: 'auto:smart-core'}
providers:
  runtime-local:
    base_url: http://localhost:3001/v1
""" + ('    api_key: ${FREELLMAPI_KEY}\n' if home == worker else '') + """    api_mode: chat_completions
platform_toolsets: {cli: [vision, video]}
""")
    token = secrets.token_hex(24)
    (worker / '.env').write_text('FREELLMAPI_KEY=' + token + '\n')
    os.environ.update(HOME=td, HERMES_HOME=str(root))
    os.chdir(td)
    from tui_gateway import server as sv
    from agent import auxiliary_client as aux, secret_scope as ss
    import tui_gateway.methods_tools as methods_tools
    assert Path(methods_tools.__file__).resolve() == ((overlay or repo) / 'tui_gateway' / 'methods_tools.py').resolve()
    print(json.dumps({'loaded_methods_tools': 'candidate' if overlay else 'installed_source'}), flush=True)
    from hermes_constants import get_hermes_home
    from tools import registry as reg
    sv._hermes_home = root
    sv._sessions = {'trader': {'profile_home': str(worker), 'agent': None, 'cwd': td, 'source': 'tui'}}
    events = []
    class Capture(logging.Handler):
        def emit(self, record):
            if 'has no resolvable' in str(record.msg):
                events.append('placeholder_warning')
    aux.logger.addHandler(Capture())
    aux.logger.setLevel(logging.INFO)
    original = aux._named_custom_api_key
    def checked_key(*args, **kwargs):
        value = original(*args, **kwargs)
        scope = ss.current_secret_scope()
        scope_value = scope.get('FREELLMAPI_KEY') if scope is not None else None
        events.append({'home': 'worker' if get_hermes_home() == worker else 'launch',
                       'scope_match': scope_value == token, 'key_match': value == token,
                       'placeholder': value == 'no-key-required',
                       'off_thread': threading.current_thread() != threading.main_thread()})
        return value
    aux._named_custom_api_key = checked_key
    ss._MULTIPLEX_ACTIVE = True
    def run_case(name, outer=False, cold=True):
        if cold:
            reg.invalidate_check_fn_cache()
        events.clear()
        from contextlib import nullcontext
        with sv._session_profile_runtime_scope(sv._sessions['trader']) if outer else nullcontext():
            response = sv.handle_request({'jsonrpc': '2.0', 'id': 1, 'method': 'tools.show',
                                          'params': {'session_id': 'trader'}})
        names = [t['name'] for section in response.get('result', {}).get('sections', []) for t in section['tools']]
        row = {'case': name, 'code': response.get('error', {}).get('code', 0),
               'vision': 'vision_analyze' in names, 'events': list(events)}
        print(json.dumps(row, sort_keys=True), flush=True)
        assert row['code'] == 0
        return row
    cold = run_case('cold_unbound')
    warm = run_case('warm_unbound', cold=False)
    bound = run_case('cold_bound', outer=True)
    bound_warm = run_case('warm_bound', outer=True, cold=False)
    assert len([x for x in cold['events'] if isinstance(x, dict)]) >= 1, 'resolver not reached'
    # The broken unscoped path bypasses caching, while the scoped candidate may cache.
    # Both are reported; only a scoped warm pass must not invoke the resolver again.
    assert not bound_warm['events'], 'scoped warm cache was unexpectedly probed'
    assert len([x for x in bound['events'] if isinstance(x, dict)]) >= 1, 'bound control not reached'
    assert bound['vision'] and not any(x == 'placeholder_warning' for x in bound['events'])
    assert all(x['home'] == 'worker' and x['scope_match'] and x['key_match'] and not x['placeholder']
               for x in bound['events'] if isinstance(x, dict))
    assert cold['vision'], 'cold discovery lost working vision tool'
    assert not any(x == 'placeholder_warning' for x in cold['events']), 'cold discovery warned'
    assert all(x['home'] == 'worker' and x['scope_match'] and x['key_match'] and not x['placeholder']
               for x in cold['events'] if isinstance(x, dict)), 'cold discovery used wrong identity'
