"""A managed worker child must not re-derive the install's dependency selection.

The gateway spawns one managed worker per turn (``gateway.session_managed_worker``)
and hands it the interpreter it already prepared. Every child that re-derived the
selection itself made the launch path re-hash EVERY enabled plugin member of EVERY
profile (171 plugin directories on this host) before it could speak, so a burst of
workers starting at once contended for the same checkout and the child's first frame
arrived after the owner's 60s HELLO deadline: the fleet-wide
``managed_worker_hello_timeout`` bursts, all pre-bind (``bound=0``).

The child therefore skips the launch path: the update tail stays the owner's
obligation, and the child keeps the environment its owner selected.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hermes_cli import venv_sync


@pytest.fixture
def checkout(tmp_path):
    """A checkout whose layout the launch path would otherwise probe."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "agent").mkdir()
    (root / "hermes_cli").mkdir()
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "install-stamp.json").write_text('{"updateMechanism": "self"}', encoding="utf-8")
    return root


def _child_argv0(root: Path) -> str:
    """The ``argv[0]`` a child of this checkout really has.

    ``python -m agent.managed_worker`` sets ``argv[0]`` to the module's own path
    under the checkout's ``agent/`` directory.
    """
    return str(root / "agent" / "managed_worker.py")


def test_the_managed_worker_child_is_recognised_by_its_own_script_identity(checkout):
    assert venv_sync._is_managed_worker_child(checkout, _child_argv0(checkout))


@pytest.mark.parametrize("argv0", [
    "hermes_cli/main.py",
    "gateway/run.py",
    "hermes_cli/source_completion.py",
    "agent/some_other_worker.py",
])
def test_no_other_entry_point_is_taken_for_a_managed_worker_child(checkout, argv0):
    assert not venv_sync._is_managed_worker_child(checkout, str(checkout / argv0))


def test_a_managed_worker_elsewhere_on_disk_is_not_this_checkout_s_child(checkout, tmp_path):
    """Exact own-script identity: the same file name in another tree is another tree's child."""
    other = tmp_path / "other" / "agent" / "managed_worker.py"
    other.parent.mkdir(parents=True)
    other.write_text("", encoding="utf-8")
    assert not venv_sync._is_managed_worker_child(checkout, str(other))


def test_the_managed_worker_child_skips_the_fleet_wide_currency_probe(checkout, monkeypatch):
    """The child must not run the probe that re-hashes every profile's plugins.

    ``pm.venv_is_current`` is the probe's public entry; a child that reached it
    would block on the shared checkout before its first frame.
    """
    calls = []

    def _probe(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    monkeypatch.setitem(sys.modules, "pm", type("pm", (), {"venv_is_current": staticmethod(_probe)}))
    monkeypatch.setattr(sys, "argv", [_child_argv0(checkout)])

    assert venv_sync.prepare_launch(checkout, []) is None
    assert calls == [], "the managed worker child re-ran the currency probe"


def test_an_ordinary_launch_still_probes_and_may_return_the_store_python(checkout, monkeypatch):
    """The skip is the child's alone: every other launch keeps the old behaviour."""
    calls = []

    def _probe(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    import sys
    # Use a class as fake pm module (like the managed worker test) but with environments
    class FakePM:
        venv_is_current = staticmethod(_probe)
        class client:
            venv_is_current = staticmethod(_probe)
        class environments:
            @staticmethod
            def named_install_state_dir():
                return None
            @staticmethod
            def owning_home_root(root):
                return None
            @staticmethod
            def payload_command_dir(root):
                return None
            @staticmethod
            def store_root(root):
                return None
            @staticmethod
            def site_packages(env):
                return checkout / "dummy"
            @staticmethod
            def venv_bin_dir(env):
                return checkout / "dummy"
            @staticmethod
            def committed_venv(root):
                return None
            @staticmethod
            def payload_venv(root):
                return None
            @staticmethod
            def _foreign_python(env):
                return None
            @staticmethod
            def _skip_foreign_environment(*a, **k):
                return None
            @staticmethod
            def _require_own_dependencies(*a, **k):
                return None
            @staticmethod
            def runtime_facts_path(root):
                return root / "dummy"
            @staticmethod
            def install_state_dir(root):
                return root / "dummy"
            @staticmethod
            def lease_generation(env):
                return lambda: None
            @staticmethod
            def recover_publication(root):
                return None
            @staticmethod
            def _publication_may_expose_plugin_code(root):
                return False
            @staticmethod
            def _warn_publication_recovery_failure(*a, **k):
                return None

    sys.modules["pm"] = FakePM

    monkeypatch.setattr(sys, "argv", [str(checkout / "hermes_cli" / "main.py")])
    monkeypatch.setattr(venv_sync, "read_install_stamp", lambda root: {"updateMechanism": "self"}, raising=False)
    # prepare_launch imports read_install_stamp from hermes_cli.steward, patch there
    monkeypatch.setattr("hermes_cli.steward.read_install_stamp", lambda root: {"updateMechanism": "self"}, raising=False)
    # command_argv returns empty list for empty argv
    monkeypatch.setattr("hermes_cli._parser.command_argv", lambda argv: [], raising=False)

    # The probe ran: the ordinary launch path is unchanged.
    venv_sync.prepare_launch(checkout, [])
    assert calls, "an ordinary launch stopped probing dependency currency"
