"""Supervise one embedded-dispatch scratch sweep outside the watcher process."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time

from hermes_cli.kanban_dir_prepare import _lease, _write_note
from hermes_cli.kanban_offload import _read_receipt


_LOG = logging.getLogger(__name__)
_LOCK = '.scratch-maintenance.lock'
_RECEIPT = '.scratch-maintenance.json'
_OVERDUE_SECONDS = 60


@dataclass(frozen=True)
class Offer:
    """An observed existing board and its physical database identity."""

    board: str
    database: str
    device: int
    inode: int


def supported() -> bool:
    return os.name == 'posix'


def _board_at(root: Path, database: Path) -> str | None:
    from hermes_cli import kanban_db as kb

    parts = database.relative_to(root).parts
    if parts == ('kanban.db',):
        return kb.DEFAULT_BOARD
    if len(parts) == 4 and parts[:2] == ('kanban', 'boards') and parts[3] == 'kanban.db':
        if kb._normalize_board_slug(parts[2]) == parts[2] and parts[2] != kb.DEFAULT_BOARD:
            return parts[2]
    return None


def _database_stat(root: Path, database: Path) -> os.stat_result:
    """Visit only directory entries on the catalogue device, without resolving aliases."""
    parts = database.relative_to(root).parts
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with contextlib.ExitStack() as stack:
        parent = os.open(root, flags)
        stack.callback(os.close, parent)
        device = os.fstat(parent).st_dev
        for part in parts[:-1]:
            entry = os.stat(part, dir_fd=parent, follow_symlinks=False)
            if entry.st_dev != device or not stat.S_ISDIR(entry.st_mode):
                raise OSError('Scratch maintenance board directory is not local')
            parent = os.open(part, flags, dir_fd=parent)
            stack.callback(os.close, parent)
            if not os.path.samestat(entry, os.fstat(parent)):
                raise OSError('Scratch maintenance board directory changed')
        entry = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
        if entry.st_dev != device or not stat.S_ISREG(entry.st_mode):
            raise OSError('Scratch maintenance database is not a local file')
        return entry


def observe(conn: sqlite3.Connection) -> Offer | None:
    """Capture a successful tick's physical board instead of an iteration alias."""
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    raw = kbc._main_db_file(conn)
    if not raw or not Path(raw).is_absolute():
        return None
    try:
        root = kbc._local_catalogue_home()
        if root is None:
            return None
        database = Path(raw)
        if not database.is_relative_to(root):
            database = root / database.relative_to(kb.kanban_home().absolute())
        board = _board_at(root, database)
        if board is None:
            return None
        physical = _database_stat(root, database)
        return Offer(board, str(database), physical.st_dev, physical.st_ino)
    except (OSError, ValueError):
        return None


def _launch(request: Offer, root: Path, lease: int) -> None:
    from hermes_cli.config_backend import BACKEND_ENV, deployment_env_names
    from hermes_constants import get_hermes_home

    keys = {
        'PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'TMPDIR', 'HERMES_RUNTIME_DIR',
        'HERMES_MANAGED', 'HERMES_MANAGED_DIR', 'HERMES_KANBAN_WORKSPACES_ROOT', BACKEND_ENV,
    } | deployment_env_names()
    env = {key: os.environ[key] for key in keys if key in os.environ}
    env.update(
        HERMES_HOME=str(get_hermes_home()), HERMES_KANBAN_HOME=str(root),
        HERMES_DISABLE_LAZY_INSTALLS='1', PYTHONPATH=str(Path(__file__).absolute().parents[1]),
    )
    with tempfile.TemporaryFile(mode='w+b', dir=root) as payload:
        payload.write(json.dumps(asdict(request)).encode())
        payload.seek(0)
        subprocess.Popen(
            [sys.executable, '-m', 'hermes_cli.kanban_scratch_maintenance', str(lease)],
            cwd='/', env=env, stdin=payload, stdout=subprocess.DEVNULL,
            pass_fds=(lease,), start_new_session=True,
        )


def _warn_overdue(receipt: Path, previous: dict, now: float) -> None:
    started = previous.get('started')
    if isinstance(started, (int, float)) and now - started >= _OVERDUE_SECONDS and not previous.get('warned'):
        _write_note(receipt, {**previous, 'warned': True})
        _LOG.warning('Terminal scratch maintenance overdue on board %s. The helper retains its slot until it exits.',
                     previous.get('board'))


def submit(offers: list[Offer]) -> None:
    """Start without awaiting workspace I/O. A lease surviving its parent bounds restarts."""
    import fcntl

    from hermes_cli import kanban_db_connect as kbc, kanban_db_workspace as kbw
    from hermes_cli.config_backend import ConfigBackendUnavailable

    if not offers or not kbw._scratch_cleanup_enabled():
        return
    try:
        root = kbc._local_catalogue_home()
        if root is None:
            return
        with contextlib.ExitStack() as leases:
            coordinator = _lease(root, '.scratch-maintenance-coordinator.lock')
            leases.callback(os.close, coordinator)
            fcntl.flock(coordinator, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease = _lease(root, _LOCK)
            leases.callback(os.close, lease)
            receipt = root / _RECEIPT
            previous = _read_receipt(receipt)
            now = time.monotonic()
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                _warn_overdue(receipt, previous, now)
                return
            boards = {request.board: request for request in offers}
            cursor = previous.get('board')
            names = sorted(boards)
            board = next((name for name in names if isinstance(cursor, str) and name > cursor), names[0])
            _write_note(receipt, {'board': board, 'started': now})
            _launch(boards[board], root, lease)
            # Close the parent's descriptor without unlocking its shared open file description.
    except BlockingIOError:
        return
    except (OSError, ValueError, ConfigBackendUnavailable):
        _LOG.warning('Could not start terminal scratch maintenance', exc_info=True)


def _matches(root: Path, request: Offer) -> bool:
    database = Path(request.database)
    try:
        if _board_at(root, database) != request.board:
            return False
        physical = _database_stat(root, database)
    except (OSError, ValueError):
        return False
    if (physical.st_dev, physical.st_ino) != (request.device, request.inode):
        return False
    if request.board == 'default':
        return True
    marker = _read_receipt(database.with_name('board.json'))
    return bool(marker) and not marker.get('archived')


def run(request: Offer, lease: int) -> None:
    """Open an existing board only, retaining cleanup's ordinary ownership fences."""
    import fcntl

    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc, kanban_db_workspace as kbw
    from hermes_cli.sqlite_safe_read import connect_tracked

    root = kbc._local_catalogue_home()
    if root is None or not os.path.samestat(
        os.stat(root / _LOCK, follow_symlinks=False), os.fstat(lease),
    ):
        return
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(lease, False)
    with kb.pin_first_board_resolution(), kb.scoped_current_board(request.board):
        if not kbw._scratch_cleanup_enabled() or not _matches(root, request):
            return
        database = Path(request.database)
        with contextlib.closing(connect_tracked(
            database.as_uri() + '?mode=rw', uri=True, timeout=0, isolation_level=None,
        )) as conn:
            conn.row_factory = sqlite3.Row
            conn.text_factory = kb._lossy_text
            if _matches(root, request):
                kbw.reap_terminal_scratch_workspaces(conn)


if __name__ == '__main__':
    import hermes_bootstrap

    try:
        run(Offer(**json.load(sys.stdin)), int(sys.argv[1]))
    except (OSError, ValueError, sqlite3.Error):
        _LOG.warning('Terminal scratch maintenance stopped before it could finish', exc_info=True)
