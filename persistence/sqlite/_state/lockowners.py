"""Who holds the SQLite write lock on state.db right now (Linux ``/proc/locks`` + macOS ``lsof``).

The "database is locked for over Ns" failure names the victim but not the holder, and the
open-descriptor scan (``holders``) cannot tell a reader from the one writer: every
Hermes process has the DB open. SQLite's unix VFS takes ``fcntl`` byte-range locks whose offsets
encode the lock kind, and the kernel exports them with the owning pid, so the holder can be named
at the moment the deadline passes. On macOS we fall back to a bounded ``lsof`` scan of the DB
and its sidecars plus the in-process writer mutex holder tracked by ``write.py``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from persistence.sqlite._state.holders import describe_holder_pid

logger = logging.getLogger("hermes_state_lockowners")

# sqlite/src/os_unix.c: UNIX_SHM_BASE = (22 + SQLITE_SHM_NLOCK) * 4 = 120; WAL lock i sits at BASE + i.
_SHM_LOCK_NAMES = {
    120: "WAL write",
    121: "WAL checkpoint",
    122: "WAL recover",
    128: "shm dead-man switch",
}
# Rollback-journal / exclusive locks on the main file live in the pending-byte page (1 GiB).
_PENDING_BYTE = 0x40000000
_MAIN_LOCK_NAMES = {
    _PENDING_BYTE: "PENDING",
    _PENDING_BYTE + 1: "RESERVED",
}


def _get_write_module():
    """Lazy import of write module to avoid circular import."""
    from persistence.sqlite._state import write
    return write


def _describe_range(sidecar: str, start: int, end: int) -> str:
    if sidecar == "-shm":
        if start in _SHM_LOCK_NAMES and end == start:
            return _SHM_LOCK_NAMES[start]
        if 123 <= start <= 127 and end == start:
            return f"WAL read slot {start - 123}"
        return f"shm bytes {start}-{end}"
    if start == end and start in _MAIN_LOCK_NAMES:
        return _MAIN_LOCK_NAMES[start]
    if start == _PENDING_BYTE + 2:
        return "SHARED range"
    return f"db bytes {start}-{end}"


def parse_proc_locks(text: str, inodes: dict[tuple[int, int], str]) -> list[tuple[int, str, str]]:
    """``(pid, lock kind, sidecar)`` for every WRITE lock on one of ``inodes``.

    ``inodes`` maps ``(st_dev, st_ino)`` to ``""`` (main file), ``"-wal"`` or ``"-shm"``. Read locks
    are dropped: they never block a writer in WAL mode. An OFD lock is reported with pid ``-1``
    (the kernel does not export its owner).
    """
    found: list[tuple[int, str, str]] = []
    for line in text.splitlines():
        fields = line.split()
        # "N: POSIX ADVISORY WRITE <pid> MAJ:MIN:INO <start> <end|EOF>"; a blocked waiter is "N: -> POSIX ...".
        if len(fields) < 8 or fields[1] == "->":
            continue
        _, _kind, _cls, access, pid_s, ident, start_s, end_s = fields[:8]
        if access != "WRITE":
            continue
        try:
            major_s, minor_s, ino_s = ident.split(":")
            dev = os.makedev(int(major_s, 16), int(minor_s, 16))
            key = (dev, int(ino_s))
            pid = int(pid_s)
            start = int(start_s)
            end = start if end_s == "EOF" else int(end_s)
        except ValueError:
            continue
        sidecar = inodes.get(key)
        if sidecar is None:
            continue
        found.append((pid, _describe_range(sidecar, start, end), sidecar))
    return found


# Upper bound on the macOS ``lsof`` scan. A writer that gave up on the lock pays this (once) before its
# error reaches the caller, so deadline-bound callers (the turn lease) budget for it.
LSOF_SCAN_TIMEOUT_S = 2.0


def _lsof_holders(db_path: Path, timeout: float = LSOF_SCAN_TIMEOUT_S) -> list[tuple[int, str]]:
    """Return PIDs with the DB or its sidecars open via bounded ``lsof -t``.

    Returns list of (pid, path) for each open file descriptor on the SQLite family.
    On error or timeout, returns empty list (caller treats as telemetry unavailable).
    """
    base = os.path.realpath(os.fspath(db_path))
    family = [base, base + "-wal", base + "-shm"]
    existing = [p for p in family if os.path.exists(p)]
    if not existing:
        return []

    try:
        # lsof -t prints only PIDs, one per line, for the given paths
        cmd = ["lsof", "-t"] + existing
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode not in (0, 1):  # 1 = no processes found
            logger.debug("lsof scan failed for %s: rc=%d stderr=%s", base, proc.returncode, proc.stderr[:200])
            return []
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.debug("lsof unavailable or timed out for %s: %s", base, exc)
        return []

    pids: list[tuple[int, str]] = []
    own_pid = os.getpid()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid = int(line)
            # Find which file this pid has open (lsof -t doesn't tell us which path)
            # For simplicity, we report the main DB path; the key info is the PID
            marker = " (this process)" if pid == own_pid else ""
            pids.append((pid, base + marker))
        except ValueError:
            continue
    return pids


def _in_process_holder_lines(db_path: Path) -> list[str]:
    """Return operator-facing lines for the in-process writer mutex holder, if any."""
    base = os.path.realpath(os.fspath(db_path))
    write_mod = _get_write_module()
    owner = write_mod.get_writer_owner(base)
    if owner is None:
        return []
    thread_name, site, since = owner
    held_for = time.monotonic() - since
    site_desc = write_mod.describe_site(site)
    return [f"in-process: thread {thread_name!r} in {site_desc} (held for {held_for:.1f}s)"]


def state_db_write_lock_holders(db_path) -> list[str]:
    """Operator-facing lines naming the processes that hold a write-class lock on ``db_path``.

    On Linux: reads ``/proc/locks`` for kernel-level byte-range locks (authoritative writer).
    On macOS: falls back to ``lsof`` for open file descriptors + in-process mutex holder.
    On other platforms: returns platform-specific telemetry note.

    Empty when nothing is held AND telemetry is available; on unsupported platforms
    returns a note that cross-process telemetry is unavailable (never "holder released").
    """
    if sys.platform.startswith("linux"):
        base = os.path.realpath(os.fspath(db_path))
        inodes: dict[tuple[int, int], str] = {}
        for sidecar in ("", "-wal", "-shm"):
            try:
                st = os.stat(base + sidecar)
            except OSError:
                continue
            inodes[(st.st_dev, st.st_ino)] = sidecar
        # /proc/locks is host-wide and served over several read()s: lock churn in other processes
        # shifts it mid-read and can skip the holder. A skip rarely repeats, so union three passes.
        held: list[tuple[int, str, str]] = []
        for _ in range(3):
            try:
                with open("/proc/locks", encoding="ascii", errors="replace") as handle:
                    text = handle.read()
            except OSError:
                return ["cross-process holder telemetry unavailable on this platform (/proc/locks read failed)"]
            held.extend(entry for entry in parse_proc_locks(text, inodes) if entry not in held)

        lines = []
        for pid, kind, sidecar in held:
            who = describe_holder_pid(pid) if pid > 0 else "OFD lock, owner pid not exported by the kernel"
            lines.append(f"{who} holds {kind} lock on {Path(base + sidecar).name}")
        return lines

    if sys.platform == "darwin":
        # macOS: lsof + in-process mutex holder
        lines = _in_process_holder_lines(db_path)
        lsof_holders = _lsof_holders(db_path)
        for pid, path in lsof_holders:
            lines.append(f"{describe_holder_pid(pid)} has {Path(path).name} open")
        if not lines:
            return ["cross-process holder telemetry unavailable on this platform (no holders detected via lsof)"]
        return lines

    # Other platforms (Windows handled separately in holders.py)
    return ["cross-process holder telemetry unavailable on this platform"]


def log_write_lock_holders(db_path, patience_s: float, holders: Optional[list[str]] = None) -> None:
    """One WARNING naming the write-lock holders at the moment a writer gave up waiting.

    Pass ``holders`` from one ``state_db_write_lock_holders`` call to share it with
    ``format_holder_summary``: on macOS each scan is an ``lsof`` subprocess."""
    if holders is None:
        holders = state_db_write_lock_holders(db_path)
    if holders:
        detail = " | ".join(holders)
    else:
        # This should not happen with the new logic, but keep as fallback
        detail = "cross-process holder telemetry unavailable on this platform"
    logger.warning(
        "state.db write lock unavailable for %.0fs (%s): %s", patience_s, Path(db_path).name, detail
    )


def format_holder_summary(db_path, patience_s: float, holders: Optional[list[str]] = None) -> str:
    """Return a concise holder summary for embedding in error messages.

    Format: "holder: <in-process label | other pid | unknown>"
    """
    if holders is None:
        holders = state_db_write_lock_holders(db_path)
    if not holders:
        return f"write lock busy for {patience_s:.0f}s (holder: unknown)"

    parts = []
    for h in holders:
        if h.startswith("in-process:"):
            # Extract the site description
            parts.append(h.replace("in-process: ", "in-process "))
        elif "has" in h and "open" in h:
            # Cross-process opener
            parts.append(h.replace(" has ", " (open) ").replace("open", "open"))
        else:
            parts.append(h)

    holder_str = ", ".join(parts)
    return f"write lock busy for {patience_s:.0f}s (holder: {holder_str})"
