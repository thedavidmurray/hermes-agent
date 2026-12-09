"""Shared Photon test isolation."""
from __future__ import annotations

import pytest

from plugins.platforms.photon import sidecar_paths


@pytest.fixture(autouse=True)
def _isolated_protected_sidecar_dir(tmp_path_factory, monkeypatch):
    """Point the shared-live-sidecar exclusion at a temporary path.

    ``_PROTECTED_SIDECAR_DIR`` names the operator's live checkout, and every install check
    resolves it. From any checkout other than that one, the resolve probes a tree inside the
    real Hermes home, which the home-I/O guard refuses. Tests exercise the exclusion logic
    against a stand-in path instead.
    """
    protected = tmp_path_factory.mktemp("protected-live") / "plugins" / "platforms" / "photon" / "sidecar"
    monkeypatch.setattr(sidecar_paths, "_PROTECTED_SIDECAR_DIR", protected)
