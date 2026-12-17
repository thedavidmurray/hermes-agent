"""Resolve where the Photon sidecar runs from and where its Node deps live.

Hosted images keep the plugin tree read-only (EROFS), so, mirroring
``resolve_whatsapp_bridge_dir``: (1) ``PHOTON_SIDECAR_DIR`` override as-is; (2) writable
source dir → run in place; (3) read-only with baked, current ``node_modules`` → in place;
(4) read-only and deps missing/stale → mirror the source files to
``$HERMES_HOME/photon/sidecar``. The mirror is refreshed by content compare; ``node_modules``
is left alone so the lockfile-vs-install-marker check triggers ``npm ci`` inside the mirror.
Resolution never happens at import time (it probes/copies on disk).
"""
from __future__ import annotations

import filecmp
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SOURCE_SIDECAR_DIR = Path(__file__).parent / "sidecar"
# Shared by independently imported profile adapters. Never rebuild this live tree.
_PROTECTED_SIDECAR_DIR = Path("/Users/djm/.hermes/hermes-agent/plugins/platforms/photon/sidecar")


def sidecar_install_protected(sidecar_dir: Path) -> bool:
    """Exclude the shared live root and aliases (including redirected node_modules).

    This is an operational install exclusion, not hostile inode/race containment.
    No probes, lockfiles, package-manager provisioning or npm may precede it.
    """
    try:
        protected = _PROTECTED_SIDECAR_DIR.resolve()
        return any(path == protected or protected in path.parents for path in (
            Path(sidecar_dir).resolve(), (Path(sidecar_dir) / "node_modules").resolve()))
    except (OSError, RuntimeError):
        return True  # unknown destination is not permission to rebuild dependencies


def protected_sidecar_install_message(sidecar_dir: Path) -> str:
    return (
        f"Photon dependency installation is disabled for shared live dependencies at "
        f"{sidecar_dir / 'node_modules'}. Existing files were left intact. "
        "Prepare and verify a separate versioned sidecar directory, then pin "
        "PHOTON_SIDECAR_DIR for a future process to that directory. Do not run npm "
        "ci/install in the live checkout or replace dependencies beneath running sidecars.")


def _runtime_export(value):
    """Select the root ESM export's supported runtime conditions, in Node order."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "." in value:
            return _runtime_export(value["."])
        for condition, target in value.items():
            if condition in {"node", "import", "default"}:
                return _runtime_export(target)
    return None  # arrays / unknown conditions fail closed rather than guess


def sidecar_dependencies_ready(sidecar_dir: Path) -> bool:
    """Structural readiness, not complete transitive importability or /healthz.

    npm creates package directories before their contents; require both SDKs'
    manifests and actual declared JS entrypoints, never a guessed root index.js.
    """
    for name in ("spectrum-ts", "@spectrum-ts/imessage"):
        package = sidecar_dir / "node_modules" / name
        try:
            manifest = json.loads((package / "package.json").read_text(encoding="utf-8-sig"))
            if not isinstance(manifest, dict) or manifest.get("name") != name:
                return False
            entry = (_runtime_export(manifest["exports"]) if "exports" in manifest
                     else manifest.get("main"))
            if not isinstance(entry, str) or not entry or Path(entry).is_absolute():
                return False
            target = (package / entry).resolve()
            if package.resolve() not in target.parents or target.suffix not in {".js", ".mjs", ".cjs"}:
                return False
            if not target.is_file():
                return False
            with target.open("rb") as handle:
                if not handle.read(1):
                    return False
        except (OSError, ValueError, RuntimeError):
            return False
    return True
# Files that define the sidecar; node_modules is deliberately absent (baked on managed
# images or installed by npm in the mirror). .npmrc rides along so a fresh resolve in
# the mirror (the `npm install` fallback when `npm ci` refuses a drifted lockfile) keeps
# the source tree's release-age gate (#134019); `npm ci` from the lockfile never reads it.
_MIRROR_FILES = (
    "index.mjs",
    "package.json",
    "package-lock.json",
    "patch-spectrum-mixed-attachments.mjs",
    "probe-contract-harness.mjs",
    "send-format.mjs",
    "stream-staleness.mjs",
    ".npmrc",
)
# Tests monkeypatch these module globals directly; the accessors honor a non-None value.
_SIDECAR_DIR: Optional[Path] = None
# Written by `hermes photon install-sidecar` on npm failure so check_requirements() can
# surface the root cause later; cleared on success.
_NPM_ERROR_LOG: Optional[Path] = None
_NPM_ERROR_LOG_MAX_CHARS = 300


def _is_in_sealed_bundle(path: Path) -> bool:
    """True when ``path`` sits under a bundled desktop payload (``install-stamp.json``
    with ``payload == "bundled"``), which is user-writable on macOS yet sealed."""
    resolved = path.resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return False
        stamp = candidate / "install-stamp.json"
        if stamp.is_file():
            try:
                data = json.loads(stamp.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                return False
            return isinstance(data, dict) and data.get("payload") == "bundled"
    return False


def sealed_bundle_deps_missing(sidecar_dir: Path) -> str:
    """Why nothing installs the deps of a sidecar the resolver left inside a sealed bundle: it only
    does that when mirroring to HERMES_HOME failed (baked, current deps run in place)."""
    return (f"Photon sidecar deps are not installed, and {sidecar_dir} is inside the desktop app, which "
            "must not be written to. Copying the sidecar to HERMES_HOME/photon/sidecar failed (see the "
            "[photon] warning in the log); make HERMES_HOME writable and retry.")


def dir_writable(path: Path) -> bool:
    """True when we can create files in ``path`` (probe, not stat — stat lies on root-squash
    / read-only bind mounts)."""
    if sidecar_install_protected(path) or _is_in_sealed_bundle(path):
        return False
    probe = path / ".hermes-write-probe"
    try:
        probe.touch()
        probe.unlink(missing_ok=True)
    except OSError:
        return False
    return True


_dir_writable = dir_writable


def _lock_newer_than_install(sidecar_dir: Path) -> bool:
    """True when the committed lockfile postdates npm's install marker
    (``node_modules/.package-lock.json``) — the same signal ``npm ci`` uses. False on any
    stat failure so an odd filesystem never blocks start."""
    lockfile = sidecar_dir / "package-lock.json"
    marker = sidecar_dir / "node_modules" / ".package-lock.json"
    try:
        return lockfile.stat().st_mtime > marker.stat().st_mtime
    except OSError:
        return False


def resolve_sidecar_dir(source_dir: Optional[Path] = None) -> Path:
    """Return the directory the sidecar should run from (see module doc)."""
    source = Path(source_dir) if source_dir is not None else SOURCE_SIDECAR_DIR
    override = os.getenv("PHOTON_SIDECAR_DIR")
    if override:
        return Path(override)
    if sidecar_install_protected(source):
        return source  # read-only resolution: never probe or mirror the shared live tree
    if _dir_writable(source):
        return source
    # Read-only tree with baked, current deps: run in place (the sidecar never writes there).
    if sidecar_dependencies_ready(source) and not _lock_newer_than_install(source):
        return source
    from hermes_constants import get_hermes_home, mkdir_under_hermes_home
    mirror = get_hermes_home() / "photon" / "sidecar"
    if sidecar_install_protected(mirror):
        return source  # a redirected profile home must not publish into the live tree
    try:
        mkdir_under_hermes_home(mirror)  # a dead profile home falls back like a read-only one
        for name in _MIRROR_FILES:
            src, dst = source / name, mirror / name
            if src.exists() and (not dst.exists() or not filecmp.cmp(str(src), str(dst), shallow=False)):
                shutil.copy2(str(src), str(dst))
        return mirror
    except OSError as exc:
        logger.warning(
            "[photon] install tree is read-only and mirroring the sidecar "
            "to %s failed (%s) — falling back to the read-only source dir; "
            "dependency installs will not be possible",
            mirror, exc)
        return source


def _sidecar_dir() -> Path:
    """Sidecar runtime dir, resolved once on first use (never at import)."""
    global _SIDECAR_DIR
    if _SIDECAR_DIR is None:
        _SIDECAR_DIR = resolve_sidecar_dir()
    return _SIDECAR_DIR


def _npm_error_log() -> Path:
    """Path of the persisted npm-failure log (derived from the sidecar dir)."""
    return _NPM_ERROR_LOG if _NPM_ERROR_LOG is not None else _sidecar_dir() / ".photon-npm-error.log"
