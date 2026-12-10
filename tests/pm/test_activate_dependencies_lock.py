"""Tests for activate_dependencies install-lock timeout branches."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pm.environments import activate_dependencies


def _setup_checkout(tmp_path: Path) -> Path:
    """Minimal checkout with install state dir."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    return root


def test_activate_dependencies_supervised_child_skips_lock_wait(tmp_path, monkeypatch):
    """Supervised child (HERMES_SUPERVISED_CHILD=1) uses timeout=0.0, never waits."""
    root = _setup_checkout(tmp_path)
    monkeypatch.setenv("HERMES_SUPERVISED_CHILD", "1")

    # Create a fake install state dir
    state_dir = root / ".hermes" / "install-state"
    state_dir.mkdir(parents=True)
    (state_dir / "environments").mkdir(parents=True)

    lock_calls = []

    from pm import environments as env_mod

    # Ensure named_install_state_dir returns None and install_state_dir returns our test dir
    monkeypatch.setattr(env_mod, "named_install_state_dir", lambda: None)
    monkeypatch.setattr(env_mod, "install_state_dir", lambda pr: state_dir)

    from hermes_cli import runtime_state

    def mock_lock(project, *, timeout):
        lock_calls.append(timeout)
        # Return a context manager yielding False (not held)
        cm = MagicMock()
        cm.__enter__ = lambda self: False
        cm.__exit__ = lambda self, *a: None
        return cm

    monkeypatch.setattr(runtime_state, "runtime_lock", mock_lock)

    # Should not raise and should call runtime_lock with timeout=0.0
    activate_dependencies(root)
    assert lock_calls == [0.0]


def test_activate_dependencies_unsupervised_uses_default_timeout(tmp_path, monkeypatch):
    """Unsupervised activation uses INSTALL_LOCK_TIMEOUT_SECONDS (10s)."""
    root = _setup_checkout(tmp_path)
    # Ensure marker not set
    monkeypatch.delenv("HERMES_SUPERVISED_CHILD", raising=False)

    # Create a fake install state dir
    state_dir = root / ".hermes" / "install-state"
    state_dir.mkdir(parents=True)
    (state_dir / "environments").mkdir(parents=True)

    lock_calls = []

    from pm import environments as env_mod

    monkeypatch.setattr(env_mod, "named_install_state_dir", lambda: None)
    monkeypatch.setattr(env_mod, "install_state_dir", lambda pr: state_dir)

    from hermes_cli import runtime_state

    def mock_lock(project, *, timeout):
        lock_calls.append(timeout)
        cm = MagicMock()
        cm.__enter__ = lambda self: False
        cm.__exit__ = lambda self, *a: None
        return cm

    monkeypatch.setattr(runtime_state, "runtime_lock", mock_lock)

    activate_dependencies(root)
    # Default timeout is INSTALL_LOCK_TIMEOUT_SECONDS = 10.0
    assert lock_calls == [10.0]
