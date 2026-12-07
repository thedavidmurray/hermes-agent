#!/usr/bin/env python3
"""Offline Photon bootstrap regression harness; ALL fixtures are retained, NO cleanup.

Run with an existing/authorized HERMES_PROBE_ROOT and Python -B. Optionally set
HERMES_PHOTON_SOURCE_ROOT to replay these identical tests against a pristine tree.
Scope: destructive npm installation exclusion, NOT general startup immutability
(the independent mixed-attachment compatibility patch is outside this contract).
No npm, provisioning, live writes, restart, deletion, or network is permitted.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import threading
import tempfile  # only pin gettempdir's cache; never create or clean a TemporaryDirectory
import types
import unittest
from unittest import mock
import uuid

sys.dont_write_bytecode = True
SOURCE = Path(os.environ.get("HERMES_PHOTON_SOURCE_ROOT", Path(__file__).resolve().parents[2])).resolve()
LIVE = Path("/Users/djm/.hermes/hermes-agent/plugins/platforms/photon/sidecar")
RUN: Path
EVENTS = []
EVENT_LOCK = threading.Lock()


def event(kind, **data):
    with EVENT_LOCK:
        EVENTS.append({"sequence": len(EVENTS), "kind": kind, **data})
        with (RUN / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(EVENTS[-1], sort_keys=True) + "\n")


def deny(*args, **kwargs):
    raise AssertionError("SAFETY TRIPWIRE: destructive/network/process operation denied")


def audit(name, args):
    if name in {"os.remove", "os.rmdir", "shutil.rmtree", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg", "subprocess.Popen", "os.system", "os.posix_spawn"}:
        raise AssertionError("SAFETY TRIPWIRE: " + name)
    if name == "open":
        path, mode, flags = args
        writing = (mode is not None and any(c in mode for c in "wax+")) or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and not isinstance(path, int):
            resolved = Path(path).resolve()
            if resolved != RUN and RUN not in resolved.parents:
                raise AssertionError("SAFETY TRIPWIRE: write outside retained run: " + str(path))
    if name in {"os.mkdir", "os.rename", "os.symlink", "os.link"}:
        destinations = args[:2] if name == "os.rename" else (args[1],) if name in {"os.symlink", "os.link"} else args[:1]
        for destination in destinations:
            resolved = Path(destination).resolve()
            if resolved != RUN and RUN not in resolved.parents:
                raise AssertionError("SAFETY TRIPWIRE: filesystem mutation outside run: " + str(destination))


def load_profile(label):
    """Real package imports, distinct module globals like multiplexed profiles."""
    name = "photon_safety_" + label + "_" + uuid.uuid4().hex
    path = SOURCE / "plugins/platforms/photon/__init__.py"
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import actual Photon package: " + str(path))
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    cli = __import__(name + ".cli", fromlist=["cli"])
    adapter = sys.modules[name + ".adapter"]
    paths = sys.modules[name + ".sidecar_paths"]
    event("import", package=name, adapter=adapter.__file__, paths=paths.__file__, cli=cli.__file__)
    return types.SimpleNamespace(adapter=adapter, paths=paths, cli=cli)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


def healthy(root, exports=False):
    for name in ("spectrum-ts", "@spectrum-ts/imessage"):
        package = root / "node_modules" / name
        manifest: dict[str, object] = {"name": name}
        if exports:
            manifest["exports"] = {".": {"types": "./dist/index.d.ts", "import": "./dist/runtime.mjs", "default": "./dist/runtime.mjs"}}
        else:
            manifest["main"] = "dist/runtime.mjs"
        put(package / "package.json", json.dumps(manifest))
        put(package / "dist/runtime.mjs", "export const ready = true;\n")
    put(root / "package-lock.json", "{}")
    put(root / "node_modules/.package-lock.json", "{}")
    os.utime(root / "package-lock.json", (1000, 1000))
    os.utime(root / "node_modules/.package-lock.json", (2000, 2000))


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino)
            for p in root.rglob("*") if p.is_file()}


class BootstrapSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile("first")
        cls.other = load_profile("second")
        import pm
        cls.pm = pm

    def setUp(self):
        self.root = RUN / (self._testMethodName + "_" + uuid.uuid4().hex)
        self.root.mkdir()
        self.a, self.p, self.c = self.profile.adapter, self.profile.paths, self.profile.cli
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)  # restores mocks ONLY; never removes fixtures
        self.stack.enter_context(mock.patch.dict(os.environ, {"PHOTON_SIDECAR_DIR": str(self.root)}))
        self.bind(self.profile, self.root)
        self.stack.enter_context(mock.patch.object(self.pm, "ensure", side_effect=deny))
        self.stack.enter_context(mock.patch.object(self.pm, "installed_package", side_effect=deny))
        self.stack.enter_context(mock.patch.object(self.a, "_dir_writable", return_value=True))
        self.stack.enter_context(mock.patch.object(self.a, "_is_in_sealed_bundle", return_value=False))
        self.stack.enter_context(mock.patch.object(self.a, "find_node_executable", return_value="/mock/npm"))
        self.stack.enter_context(mock.patch.object(self.a, "with_hermes_node_path", return_value={}))
        event("test_begin", test=self.id(), fixture=str(self.root))

    def bind(self, profile, root):
        self.stack.enter_context(mock.patch.object(profile.paths, "_SIDECAR_DIR", root))
        self.stack.enter_context(mock.patch.object(profile.adapter, "_sidecar_dir", return_value=root))
        self.stack.enter_context(mock.patch.object(profile.cli, "_sidecar_dir", return_value=root))

    def protect(self, profile, root):
        # create=True is deliberate: pristine baseline lacks the new private constant.
        self.stack.enter_context(mock.patch.object(profile.paths, "_PROTECTED_SIDECAR_DIR", root, create=True))

    def refused(self, function, code="SIDECAR_INSTALL_PROTECTED"):
        with self.assertRaises(self.a.PhotonSidecarStartupError) as caught:
            function()
        self.assertEqual(caught.exception.code, code)
        self.assertIs(caught.exception.retryable, False)
        return str(caught.exception)

    def no_install_io(self, profile):
        guards = []
        for owner, attr, create in ((subprocess, "run", False), (profile.adapter, "find_node_executable", False),
                                    (profile.cli, "find_node_executable", False), (profile.adapter, "_dir_writable", False),
                                    (profile.paths, "_dir_writable", False), (profile.adapter, "open", True)):
            guards.append(self.stack.enter_context(mock.patch.object(owner, attr, side_effect=deny, create=create)))
        return guards

    def test_skeleton_is_not_installed(self):
        for name in ("spectrum-ts", "@spectrum-ts/imessage"):
            (self.root / "node_modules" / name).mkdir(parents=True)
        self.assertIs(self.a.sidecar_deps_installed(), False, "directory skeleton must not count as an installed SDK")

    def test_main_dist_entrypoints_ready(self):
        healthy(self.root)
        self.assertFalse((self.root / "node_modules/spectrum-ts/index.js").exists())
        self.assertIs(self.a.sidecar_deps_installed(), True)

    def test_exports_only_dist_entrypoints_ready(self):
        healthy(self.root, exports=True)
        self.assertIs(self.a.sidecar_deps_installed(), True)

    def test_invalid_manifests_and_entrypoints_refuse(self):
        invalid = {
            "malformed": "{", "non_object": "[]", "wrong_name": json.dumps({"name": "other", "main": "dist/runtime.mjs"}),
            "no_entry": json.dumps({"name": "spectrum-ts"}), "missing": json.dumps({"name": "spectrum-ts", "main": "dist/missing.js"}),
            "escaping": json.dumps({"name": "spectrum-ts", "main": "../escaped.js"}),
            "absolute": json.dumps({"name": "spectrum-ts", "main": str(self.root / "absolute.js")}),
            "empty_entry": json.dumps({"name": "spectrum-ts", "main": ""}),
            "types_only": json.dumps({"name": "spectrum-ts", "exports": {"types": "./dist/runtime.mjs"}}),
            "exports_missing": json.dumps({"name": "spectrum-ts", "main": "dist/runtime.mjs", "exports": {".": "./absent.js"}}),
        }
        for label, manifest in invalid.items():
            with self.subTest(label=label):
                root = self.root / label
                healthy(root)
                put(root / "node_modules/spectrum-ts/package.json", manifest)
                put(root / "node_modules/escaped.js", "export {};\n")
                put(self.root / "absolute.js", "export {};\n")
                with mock.patch.object(self.a, "_sidecar_dir", return_value=root):
                    self.assertIs(self.a.sidecar_deps_installed(), False)
        for label in ("empty_file", "symlink_escape", "missing_manifest", "second_sdk_missing"):
            with self.subTest(label=label):
                root = self.root / label
                if label == "missing_manifest":
                    (root / "node_modules/spectrum-ts").mkdir(parents=True)
                    (root / "node_modules/@spectrum-ts/imessage").mkdir(parents=True)
                elif label == "second_sdk_missing":
                    put(root / "node_modules/spectrum-ts/package.json", json.dumps({"name": "spectrum-ts", "main": "dist/runtime.mjs"}))
                    put(root / "node_modules/spectrum-ts/dist/runtime.mjs", "export {};\n")
                else:
                    healthy(root)
                    if label == "empty_file":
                        put(root / "node_modules/spectrum-ts/dist/runtime.mjs", "")
                    else:
                        put(root / "outside.js", "export {};\n")
                        (root / "node_modules/spectrum-ts/escape.js").symlink_to(root / "outside.js")
                        put(root / "node_modules/spectrum-ts/package.json", json.dumps({"name": "spectrum-ts", "main": "escape.js"}))
                with mock.patch.object(self.a, "_sidecar_dir", return_value=root):
                    self.assertIs(self.a.sidecar_deps_installed(), False)

    def test_exact_live_root_readonly_dry_run(self):
        self.bind(self.profile, LIVE)
        guards = self.no_install_io(self.profile)
        with mock.patch.object(self.a, "sidecar_deps_installed", return_value=False), mock.patch.dict(os.environ, {"PHOTON_SIDECAR_DIR": str(LIVE)}):
            message = self.refused(self.a._ensure_sidecar_deps_blocking)
            self.assertIn(str(LIVE / "node_modules"), message)
            self.refused(self.a._reinstall_sidecar_deps)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(self.c.dispatch(argparse.Namespace(photon_command="install-sidecar")), 1)
            self.assertIn(str(LIVE / "node_modules"), stderr.getvalue())
            self.assertEqual(self.p.resolve_sidecar_dir(LIVE), LIVE)
            self.assertIs(self.p.dir_writable(LIVE), False)
        for guard in guards:
            guard.assert_not_called()
        self.pm.ensure.assert_not_called()
        self.pm.installed_package.assert_not_called()
        print("DRY-RUN protected node_modules: " + str(LIVE / "node_modules"), flush=True)
        event("live_guard_dry_run", protected_node_modules=str(LIVE / "node_modules"), install_calls=0)

    def test_synthetic_protected_missing_healthy_stale_unchanged(self):
        self.protect(self.profile, self.root)
        guards = self.no_install_io(self.profile)
        self.refused(self.a._ensure_sidecar_deps_blocking)
        self.assertEqual(list(self.root.iterdir()), [])
        healthy(self.root)
        before = snapshot(self.root)
        self.a._ensure_sidecar_deps_blocking()
        # A healthy install may be consumed, but neither direct nor explicit CLI
        # installation is authorized to destructively rebuild it.
        self.refused(self.a._reinstall_sidecar_deps)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.c._install_sidecar(), 1)
        self.assertEqual(snapshot(self.root), before)
        os.utime(self.root / "package-lock.json", (3000, 3000))
        stale = snapshot(self.root)
        self.refused(self.a._ensure_sidecar_deps_blocking)
        self.refused(self.a._reinstall_sidecar_deps)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(self.c._install_sidecar(), 1)
        self.assertIn(str(self.root / "node_modules"), stderr.getvalue())
        self.assertEqual(snapshot(self.root), stale)
        self.assertFalse((self.root / ".photon-install.lock").exists())
        for guard in guards:
            guard.assert_not_called()
        self.pm.ensure.assert_not_called()
        self.pm.installed_package.assert_not_called()

    def test_protected_aliases_refuse(self):
        target = self.root / "protected"
        healthy(target)
        self.protect(self.profile, target)
        alias = self.root / "alias"
        alias.symlink_to(target, target_is_directory=True)
        redirected = self.root / "redirected"
        redirected.mkdir()
        (redirected / "node_modules").symlink_to(target / "node_modules", target_is_directory=True)
        descendant = target / "nested"
        descendant.mkdir()
        before = snapshot(target)
        guards = self.no_install_io(self.profile)
        for path in (alias, redirected, descendant):
            with self.subTest(path=str(path)), mock.patch.object(self.a, "_sidecar_dir", return_value=path), mock.patch.object(self.c, "_sidecar_dir", return_value=path):
                self.refused(self.a._reinstall_sidecar_deps)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(self.c._install_sidecar(), 1)
        self.assertEqual(snapshot(target), before)
        for guard in guards:
            guard.assert_not_called()

    def test_parallel_independent_imports_protected_refuse(self):
        self.assertIsNot(self.a, self.other.adapter)
        self.assertIsNot(self.p, self.other.paths)
        self.bind(self.other, self.root)
        self.protect(self.profile, self.root)
        self.protect(self.other, self.root)
        guards = self.no_install_io(self.profile) + self.no_install_io(self.other)
        barrier = threading.Barrier(2)
        outcomes = []
        def worker(profile):
            try:
                barrier.wait(timeout=5)
                profile.adapter._ensure_sidecar_deps_blocking()
            except BaseException as exc:
                outcomes.append((type(exc).__name__, getattr(exc, "code", None), getattr(exc, "retryable", None)))
        threads = [threading.Thread(target=worker, args=(profile,)) for profile in (self.profile, self.other)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
            self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes, [("PhotonSidecarStartupError", "SIDECAR_INSTALL_PROTECTED", False)] * 2)
        self.assertEqual(list(self.root.iterdir()), [])
        for guard in guards:
            guard.assert_not_called()

    def test_unprotected_ci_timeout_refuses(self):
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(["npm", "ci"], 600)) as npm:
            self.refused(self.a._ensure_sidecar_deps_blocking, "SIDECAR_DEPS_INSTALL_FAILED")
        self.assertEqual([c.args[0][1] for c in npm.call_args_list], ["ci"])
        self.assertEqual(npm.call_args.kwargs["timeout"], self.a._NPM_REINSTALL_TIMEOUT)

    def test_unprotected_fallback_timeout_refuses(self):
        failure = subprocess.CompletedProcess(["npm", "ci"], 1, "", "ci failed")
        with mock.patch.object(subprocess, "run", side_effect=[failure, subprocess.TimeoutExpired(["npm", "install"], 600)]) as npm:
            self.refused(self.a._ensure_sidecar_deps_blocking, "SIDECAR_DEPS_INSTALL_FAILED")
        self.assertEqual([c.args[0][1] for c in npm.call_args_list], ["ci", "install"])
        self.assertTrue(all(c.kwargs["timeout"] == self.a._NPM_REINSTALL_TIMEOUT for c in npm.call_args_list))

    def test_unprotected_nonzero_refresh_refuses_even_old_files_exist(self):
        healthy(self.root)
        os.utime(self.root / "package-lock.json", (3000, 3000))
        failure = subprocess.CompletedProcess(["npm"], 7, "", "synthetic npm failure")
        with mock.patch.object(subprocess, "run", return_value=failure) as npm:
            message = self.refused(self.a._ensure_sidecar_deps_blocking, "SIDECAR_DEPS_INSTALL_FAILED")
        self.assertIn("synthetic npm failure", message)
        self.assertEqual([c.args[0][1] for c in npm.call_args_list], ["ci", "install"])

    def test_incomplete_npm_success_cannot_start(self):
        # Bypass adapter construction only; exercise its actual startup and async ensure.
        adapter = object.__new__(self.a.PhotonAdapter)
        adapter._node_bin = "/mock/node"
        reaper = mock.AsyncMock(side_effect=deny)
        patcher = mock.AsyncMock(side_effect=deny)
        with mock.patch.object(adapter, "_reap_stale_sidecar", reaper), mock.patch.object(adapter, "_apply_spectrum_patch", patcher), mock.patch.object(subprocess, "Popen", side_effect=deny) as spawn:
            def incomplete(*args, **kwargs):
                for name in ("spectrum-ts", "@spectrum-ts/imessage"):
                    (self.root / "node_modules" / name).mkdir(parents=True, exist_ok=True)
                return subprocess.CompletedProcess(args[0], 0, "", "")
            with mock.patch.object(subprocess, "run", side_effect=incomplete) as npm:
                self.refused(lambda: asyncio.run(adapter._start_sidecar()), "SIDECAR_DEPS_MISSING")
            self.assertEqual(npm.call_count, 1)
            spawn.assert_not_called()
            reaper.assert_not_awaited()
            patcher.assert_not_awaited()

    @unittest.skipUnless(os.name == "posix", "actual flock witness requires POSIX")
    def test_actual_flock_serializes_independent_imports(self):
        import fcntl
        self.bind(self.other, self.root)
        first_install = threading.Event()
        second_flock_attempt = threading.Event()
        release_first = threading.Event()
        install_calls = []
        errors = []
        real_flock = fcntl.flock
        def observed_flock(fd, operation):
            if threading.current_thread().name == "photon-second" and operation == fcntl.LOCK_EX:
                event("second_flock_attempt", fixture=str(self.root))
                second_flock_attempt.set()
            result = real_flock(fd, operation)
            if operation == fcntl.LOCK_EX:
                event("flock_acquired", thread=threading.current_thread().name)
            return result
        def install():
            install_calls.append(threading.current_thread().name)
            event("install_enter", thread=threading.current_thread().name)
            # Deliberately publish an npm-style skeleton while holding the lock.
            for name in ("spectrum-ts", "@spectrum-ts/imessage"):
                (self.root / "node_modules" / name).mkdir(parents=True, exist_ok=True)
            first_install.set()
            if not release_first.wait(10):
                raise AssertionError("parent did not release retained fixture install")
            healthy(self.root)
            event("install_complete", thread=threading.current_thread().name)
        def worker(profile):
            try:
                profile.adapter._ensure_sidecar_deps_blocking()
                event("ensure_return", thread=threading.current_thread().name)
            except BaseException as exc:
                errors.append(repr(exc))
        # Only external installation is faked; open(), lock acquisition and recheck are real.
        with mock.patch.object(self.a, "_reinstall_sidecar_deps", side_effect=install), mock.patch.object(self.other.adapter, "_reinstall_sidecar_deps", side_effect=install), mock.patch.object(fcntl, "flock", side_effect=observed_flock):
            first = threading.Thread(target=worker, args=(self.profile,), name="photon-first")
            second = threading.Thread(target=worker, args=(self.other,), name="photon-second")
            first.start()
            try:
                self.assertTrue(first_install.wait(10))
                second.start()
                self.assertTrue(second_flock_attempt.wait(10))
                # Kernel nonblocking independent descriptor proves the first really owns flock.
                with (self.root / ".photon-install.lock").open("a+b") as witness:
                    with self.assertRaises(BlockingIOError):
                        real_flock(witness.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(install_calls, ["photon-first"])
            finally:
                release_first.set()
                first.join(15)
                if second.ident is not None:
                    second.join(15)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(install_calls, ["photon-first"])
        self.assertIs(self.a.sidecar_deps_installed(), True)
        sequence = [item["kind"] for item in EVENTS if item.get("kind") in {"install_complete", "flock_acquired"}]
        self.assertEqual(sequence[-2:], ["install_complete", "flock_acquired"])
        self.assertTrue((self.root / ".photon-install.lock").is_file())


def main():
    global RUN
    base = os.environ.get("HERMES_PROBE_ROOT")
    if not base:
        raise SystemExit("HERMES_PROBE_ROOT is required; no implicit temp directory and no cleanup")
    root = Path(base).expanduser().resolve()
    if root == LIVE or LIVE in root.parents:
        raise SystemExit("Refusing fixture root inside protected live sidecar")
    root.mkdir(parents=True, exist_ok=True)
    RUN = root / ("photon-bootstrap-" + uuid.uuid4().hex)
    RUN.mkdir()
    # Resolve platform metadata before denying all child processes (macOS may use uname).
    platform.processor()
    platform.platform()
    sys.path.insert(0, str(SOURCE))
    os.environ["HERMES_HOME"] = str(RUN / "hermes-home")
    os.environ["HOME"] = str(RUN / "user-home")
    os.environ["TMPDIR"] = str(RUN / "scratch")
    for name in ("hermes-home", "user-home", "scratch"):
        (RUN / name).mkdir()
    # Imported Hermes utilities call gettempdir(); avoid its create/unlink discovery
    # probe by preselecting our retained directory without weakening delete tripwires.
    tempfile.tempdir = str(RUN / "scratch")
    sys.addaudithook(audit)
    with contextlib.ExitStack() as fence:
        for owner, attribute in ((os, "unlink"), (os, "remove"), (os, "rmdir"), (shutil, "rmtree"),
                                 (Path, "unlink"), (Path, "rmdir"), (socket.socket, "connect"),
                                 (socket.socket, "connect_ex"), (socket.socket, "bind"), (socket, "create_connection"),
                                 (socket.socket, "sendto"), (socket, "getaddrinfo"),
                                 (subprocess, "Popen"), (subprocess, "run")):
            fence.enter_context(mock.patch.object(owner, attribute, side_effect=deny))
        event("run_begin", source=str(SOURCE), retained_root=str(RUN), cleanup=False,
              scope="destructive npm installation exclusion only",
              hashes={name: hashlib.sha256((SOURCE / "plugins/platforms/photon" / name).read_bytes()).hexdigest()
                      for name in ("adapter.py", "sidecar_paths.py", "cli.py")})
        print("Retained fixtures (NO CLEANUP): " + str(RUN), flush=True)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(BootstrapSafety)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        summary = {"tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
                   "skipped": len(result.skipped), "successful": result.wasSuccessful(), "cleanup": False,
                   "source": str(SOURCE), "retained_root": str(RUN)}
        put(RUN / "summary.json", json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, sort_keys=True), flush=True)
        return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
