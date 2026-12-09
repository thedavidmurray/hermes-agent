"""Done-claim checks for ``kanban_complete``: a blocking code gate plus a shadow Jev judge.

Code layer (blocking, deterministic). The completion metadata is the claim. Each cited literal
is checked against the repo:

* every cited commit exists in the repo (``commit`` / ``commits`` / ``candidate_commit`` ...);
* every claimed in-repo file (``changed_files``) is touched by the cited commits' diff;
* the cited test command (``test_command``) exits 0 when re-run in the repo;
* claiming in-repo file changes without citing a commit is "no evidence" and blocks.

A completion that cites no code literals at all (research, reviews, ops) has nothing to falsify
and passes. Infrastructure problems the worker cannot fix (re-run timeout, git missing) fail
open and are logged, so the gate can only block on a claim that is checkably false or missing.

Jev layer (shadow only, never blocks). After a successful completion a detached process asks
TypeSafe Jev one request per card: one ``noul`` per acceptance criterion ("Does this evidence
show criterion N is met?") plus an ``all_met`` roll-up, with the full card body, summary,
metadata and code-gate result in the state. Every answer (or the outage) is appended to
``<board dir>/done_check/jev.jsonl`` keyed by card id. ``scripts/kanban_done_check_calibrate.py``
joins those answers to verifier verdicts and runs ``jev calibrate``; Jev may gate only if a
threshold reaches 0.95 precision at the Wilson lower bound.

Config (``kanban.done_check`` in config.yaml):
  mode: enforce | shadow | off     (default enforce; shadow logs code verdicts without blocking)
  test_timeout_seconds: 300        (re-run budget; a timeout fails open and is logged)
  jev: true                        (spawn the shadow judge after each completion)
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

COMMIT_KEYS = ("commit", "commits", "candidate_commit", "candidate_sha", "merge_commit",
               "integrated_sha", "head_commit")
FILE_KEYS = ("changed_files", "files_changed")
REPO_KEYS = ("repo", "worktree", "clone", "repo_path")
TEST_KEYS = ("test_command", "test_cmd")
_SHA = re.compile(r"^[0-9a-fA-F]{7,40}$")
DEFAULT_TEST_TIMEOUT = 300
# Where else a cited commit may legitimately live: workers commit in herdr worktrees, project
# clones and offload volumes that the card's metadata often doesn't name. A sha found in ANY of
# these object stores counts as existing (sha collisions at >=7 hex across local repos are
# negligible); a sha found in none of them is a false claim.
DEFAULT_REPO_ROOTS = ("~/.hermes/hermes-agent", "~/claude-projects", "~/claude-projects/*",
                      "~/claude-projects/projects/*", "~/.hermes", "~/.herdr/worktrees/*/*",
                      "~/claude-projects/.worktrees/*", "/Volumes/MacOffload/dev/*/*")


class DoneCheckRejected(Exception):
    """The code gate refused the completion; ``result.reasons`` says why."""

    def __init__(self, result: CodeCheckResult):
        self.result = result
        super().__init__("; ".join(result.reasons))


@dataclass
class CodeCheckResult:
    verdict: str = "pass"  # pass | block | skip
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    repo: Optional[str] = None
    commits: list[str] = field(default_factory=list)
    files_checked: list[str] = field(default_factory=list)
    files_skipped: list[str] = field(default_factory=list)
    test_command: Optional[str] = None
    test_exit: Optional[int] = None
    test_seconds: Optional[float] = None
    test_tail: Optional[str] = None

    def block(self, reason: str) -> None:
        self.verdict = "block"
        self.reasons.append(reason)

    def as_dict(self) -> dict:
        return asdict(self)


# ── evidence extraction ─────────────────────────────────────────────────────

def _as_list(value: Any) -> list:
    """Metadata scalars sometimes arrive stringified by the tool channel; accept a JSON
    list in a string as the list it encodes."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return parsed
            except ValueError:
                pass
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def cited_commits(metadata: dict) -> tuple[list[str], list[str]]:
    """(sha-shaped commit literals, non-sha values found under commit keys)."""
    shas, prose = [], []
    for key in COMMIT_KEYS:
        for item in _as_list(metadata.get(key)):
            if isinstance(item, dict):
                item = item.get("sha") or item.get("commit")
            if not isinstance(item, str) or not item.strip():
                continue
            (shas if _SHA.match(item.strip()) else prose).append(item.strip())
    seen: set[str] = set()
    return [s for s in shas if not (s in seen or seen.add(s))], prose


def claimed_files(metadata: dict) -> list[str]:
    out = []
    for key in FILE_KEYS:
        for item in _as_list(metadata.get(key)):
            if isinstance(item, dict):
                item = item.get("path") or item.get("file")
            if isinstance(item, str) and item.strip():
                # "path/to/file (new)" or "path: note" -> the path
                out.append(re.split(r"\s+\(|:\s", item.strip(), maxsplit=1)[0].strip())
    return out


def cited_test_command(metadata: dict) -> Optional[str]:
    for key in TEST_KEYS:
        value = metadata.get(key)
        verification = metadata.get("verification")
        if value is None and isinstance(verification, dict):
            value = verification.get(key)
        if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            value = " && ".join(value)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


# ── git helpers ─────────────────────────────────────────────────────────────

_GIT_ENV = {"GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}


def _git(repo: str, *args: str, timeout: int = 20) -> subprocess.CompletedProcess:
    """Never fetches (partial clones would lazily hit the network); a timeout or missing git
    comes back as returncode -1 so callers treat it as 'unknown', not 'false'."""
    try:
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                              timeout=timeout, check=False, stdin=subprocess.DEVNULL,
                              env={**os.environ, **_GIT_ENV})
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(args, -1, "", str(exc))


def _toplevel(path: str) -> Optional[str]:
    if not path or not os.path.isdir(path):
        return None
    try:
        proc = _git(path, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _commit_exists(repo: str, sha: str) -> Optional[bool]:
    """True/False, or None when git could not answer (timeout, broken repo)."""
    proc = _git(repo, "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}")
    if proc.returncode == 0:
        return True
    return None if proc.returncode < 0 else False


def _touched_files(repo: str, sha: str, base: Optional[str]) -> Optional[set[str]]:
    if base:
        proc = _git(repo, "diff", "--name-only", base, sha)
    else:
        proc = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "-m",
                    "--first-parent", sha)
    if proc.returncode != 0:
        return None
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def candidate_repos(metadata: dict, workspace_path: Optional[str], cwd: Optional[str]) -> list[str]:
    """Git toplevels to look for the cited commits in, most specific first."""
    raw = [v for k in REPO_KEYS for v in _as_list(metadata.get(k)) if isinstance(v, str)]
    raw += [workspace_path or "", cwd or ""]
    out: list[str] = []
    for path in raw:
        top = _toplevel(os.path.expanduser(path.strip())) if path else None
        if top and top not in out:
            out.append(top)
    return out


def _common_dir(top: str) -> Optional[str]:
    """Shared object-store dir of the repo at ``top``, read from disk (no git subprocess, so
    scanning thousands of worktrees stays cheap)."""
    dot = os.path.join(top, ".git")
    try:
        if os.path.isdir(dot):
            return os.path.realpath(dot)
        with open(dot, encoding="utf-8") as fh:
            line = fh.readline().strip()
        if not line.startswith("gitdir:"):
            return None
        gitdir = os.path.realpath(os.path.join(top, line[7:].strip()))
        common = os.path.join(gitdir, "commondir")
        if os.path.isfile(common):
            with open(common, encoding="utf-8") as fh:
                return os.path.realpath(os.path.join(gitdir, fh.readline().strip()))
        return gitdir
    except OSError:
        return None


_DISCOVERY_TTL = 900.0
_discovery_cache: dict[tuple, tuple[float, list[str]]] = {}


def _in_history(repo: str, claim: str, prefixes: Iterable[str]) -> bool:
    """Path appears in any commit on any ref (git failure counts as 'maybe', i.e. True)."""
    rel = os.path.relpath(claim, repo) if os.path.isabs(claim) else claim
    paths = [os.path.normpath(os.path.join(p, rel)) for p in prefixes] or [rel]
    proc = _git(repo, "log", "--all", "-1", "--format=%H", "--", *paths, timeout=30)
    return proc.returncode != 0 or bool(proc.stdout.strip())


def _untracked_existing(repo: str, claim: str, prefixes: Iterable[str]) -> bool:
    """The claimed path exists under the repo but git doesn't track it."""
    rel = os.path.relpath(claim, repo) if os.path.isabs(claim) else claim
    for p in prefixes:
        path = os.path.normpath(os.path.join(repo, p, rel))
        if os.path.exists(path):
            proc = _git(repo, "ls-files", "--error-unmatch", "--", path, timeout=10)
            return proc.returncode == 1  # 1 = not tracked; <0 = git failed -> treat as tracked
    return False


def _repo_roots() -> tuple[str, ...]:
    """``HERMES_DONE_CHECK_REPO_ROOTS`` (os.pathsep-separated globs) overrides the defaults."""
    env = os.environ.get("HERMES_DONE_CHECK_REPO_ROOTS")
    if env is not None:
        return tuple(p for p in env.split(os.pathsep) if p)
    return DEFAULT_REPO_ROOTS


def discover_repos(roots: Iterable[str], skip: Iterable[str] = ()) -> list[str]:
    """One representative toplevel per distinct object store under ``roots`` (globs)."""
    roots = tuple(roots)
    hit = _discovery_cache.get(roots)
    if hit is None or time.monotonic() - hit[0] > _DISCOVERY_TTL:
        hit = (time.monotonic(), _scan_repos(roots))
        _discovery_cache[roots] = hit
    skipped = {c for c in (_common_dir(s) for s in skip) if c}
    return [r for r in hit[1] if _common_dir(r) not in skipped]


def _scan_repos(roots: tuple) -> list[str]:
    import glob
    seen: set[str] = set()
    out: list[str] = []
    for pattern in roots:
        for path in sorted(glob.glob(os.path.expanduser(pattern))):
            if not os.path.isdir(path) or not os.path.exists(os.path.join(path, ".git")):
                continue
            common = _common_dir(path)
            if common and common not in seen:
                seen.add(common)
                out.append(path)
    return out


def _clean_path(claim: str) -> bool:
    """Only literal paths are checkable; prose ('tour mp4s + reports'), globs and ranges aren't."""
    return bool(claim) and not re.search(r"\s|[*?\[\]{}+,–…]|^\w+:(?!/)", claim)


def _match_claim(claim: str, top: str, touched: set[str], prefixes: Iterable[str]) -> Optional[bool]:
    """True/False = in-repo claim matched/unmatched; None = outside this repo (unverifiable)."""
    claim = os.path.expanduser(claim)
    if os.path.isabs(claim):
        real_top = os.path.realpath(top)
        real = os.path.realpath(claim)
        if not (real == real_top or real.startswith(real_top + os.sep)):
            return None
        rel = os.path.relpath(real, real_top)
    else:
        rel = os.path.normpath(claim)
    if rel.startswith(".."):
        return None
    rel = rel.rstrip("/")
    if rel in touched or any(os.path.normpath(os.path.join(p, rel)) in touched for p in prefixes):
        return True
    # suffix in either direction (claim relative to a subproject, or repo-relative claim made
    # from a nested worktree) and directory claims ('docs/foo/' covers files beneath it)
    return any(t.endswith("/" + rel) or rel.endswith("/" + t) or t.startswith(rel + "/")
               or ("/" + rel + "/") in ("/" + t) for t in touched)


# ── the code gate ───────────────────────────────────────────────────────────

def run_code_check(metadata: Optional[dict], *, workspace_path: Optional[str] = None,
                   cwd: Optional[str] = None, test_timeout: int = DEFAULT_TEST_TIMEOUT,
                   run_tests: bool = True) -> CodeCheckResult:
    res = CodeCheckResult()
    md = metadata if isinstance(metadata, dict) else {}
    shas, prose = cited_commits(md)
    files = claimed_files(md)
    test_cmd = cited_test_command(md)
    res.commits, res.test_command = shas, test_cmd
    if prose and not shas:
        res.warnings.append(f"commit field is not a sha, ignored: {prose[0][:80]!r}")
    if not shas and not files and not test_cmd:
        res.verdict = "skip"  # no code literals claimed: nothing to falsify
        return res

    repos = candidate_repos(md, workspace_path, cwd)
    explicit_repo = any(str(md.get(k) or "").strip() for k in REPO_KEYS)
    repo = None
    if shas:
        table = {r: {s: _commit_exists(r, s) for s in shas} for r in repos}
        if not any(all(v.values()) for v in table.values()):
            # cited repo/workspace doesn't hold them: look in every local object store
            for extra in discover_repos(_repo_roots(), skip=repos):
                table[extra] = {s: _commit_exists(extra, s) for s in shas}
                repos.append(extra)
                if all(table[extra].values()):
                    break
        repo = next((r for r in repos if all(table[r].values())), None)
        if repo is None:
            missing = [s for s in shas if not any(table[r][s] for r in repos)]
            unknown = [s for s in missing if any(table[r][s] is None for r in repos)]
            if unknown:
                res.warnings.append("git could not answer for " + ", ".join(unknown)
                                    + " (timeout/broken repo); not verified (fail open)")
                missing = [s for s in missing if s not in unknown]
            if missing:
                where = ", ".join(repos) or "no git repo (set metadata.repo)"
                res.block(f"cited commit(s) not found: {', '.join(missing)} in {where}")
            repo = next((r for r in repos if any(table[r].values())), repos[0] if repos else None)
    else:
        repo = repos[0] if repos else None
    res.repo = repo

    if files and repo:
        prefix = ""
        for path in [*(v for k in REPO_KEYS for v in _as_list(md.get(k)) if isinstance(v, str)),
                     workspace_path or "", cwd or ""]:
            if path and os.path.isdir(os.path.expanduser(path)) and _toplevel(os.path.expanduser(path)) == repo:
                prefix = os.path.relpath(os.path.realpath(os.path.expanduser(path)),
                                         os.path.realpath(repo))
                break
        prefixes = [p for p in ("", prefix) if p != "."]
        in_repo = [f for f in files if _clean_path(f)
                   and _match_claim(f, repo, {f}, prefixes) is not None]
        res.files_skipped = [f for f in files if f not in in_repo]
        if in_repo and not shas:
            # No commit cited (vault notes, uncommitted reports): the literal we CAN check is
            # that each claimed file exists. A claimed file that exists nowhere = false claim.
            res.warnings.append("changed_files claimed without a commit; checked existence only")
            roots = [repo, *(os.path.join(repo, p) for p in prefixes if p)]
            if workspace_path:
                roots.append(workspace_path)
            # absent = not on disk AND never committed on any branch of the repo (work often
            # lands on a branch/worktree other than the checkout the card names)
            absent = [f for f in in_repo if not any(
                os.path.exists(os.path.join(r, os.path.expanduser(f))) for r in roots)
                and not _in_history(repo, f, prefixes)]
            if absent and not explicit_repo:
                res.warnings.append("claimed files not found and no repo named (metadata.repo/"
                                    "worktree); unverifiable: " + ", ".join(absent[:5]))
                absent = []
            res.files_checked = [f for f in in_repo if f not in absent]
            if absent and len(absent) == len(in_repo):
                res.block("claimed changed_files exist nowhere and no commit is cited: "
                          + ", ".join(absent[:10]))
            elif absent:
                res.warnings.append("some claimed files absent (deleted?): " + ", ".join(absent[:5]))
        elif in_repo and res.verdict != "block":
            base = md.get("base") or md.get("base_sha")
            base = base if isinstance(base, str) and _SHA.match(base.strip()) else None
            touched: Optional[set[str]] = set()
            for sha in shas:
                part = _touched_files(repo, sha, base)
                if part is None:
                    touched = None
                    break
                touched |= part
            unmatched = [] if touched is None else [
                f for f in in_repo if not _match_claim(f, repo, touched, prefixes)]
            # A claimed file the commits don't touch is still honest when it lives outside git
            # (untracked/ignored config, .env) and exists on disk: verify existence instead.
            outside = [f for f in unmatched if _untracked_existing(repo, f, prefixes)]
            if outside:
                res.warnings.append("claimed files outside git, existence checked only: "
                                    + ", ".join(outside[:5]))
                unmatched = [f for f in unmatched if f not in outside]
            if touched is None:
                res.warnings.append("git diff failed; changed_files not verified (fail open)")
            else:
                res.files_checked = in_repo
            if unmatched:
                res.block("claimed changed_files not touched by the cited commit(s): "
                          + ", ".join(unmatched[:10]))
    elif files:
        res.files_skipped = files

    if test_cmd and run_tests:
        test_cwd = md.get("test_cwd") if isinstance(md.get("test_cwd"), str) else None
        test_cwd = os.path.expanduser(test_cwd) if test_cwd else (workspace_path if workspace_path
                   and os.path.isdir(workspace_path) and not repo else repo or cwd)
        started = time.monotonic()
        try:
            proc = subprocess.run(["/bin/bash", "-lc", test_cmd], cwd=test_cwd or None,
                                  capture_output=True, text=True, timeout=test_timeout,
                                  check=False, stdin=subprocess.DEVNULL)
            res.test_exit = proc.returncode
            res.test_tail = (proc.stdout + proc.stderr)[-600:]
            if proc.returncode != 0:
                res.block(f"cited test_command exited {proc.returncode} on re-run "
                          f"(cwd {test_cwd}): {test_cmd[:200]}")
        except subprocess.TimeoutExpired:
            res.warnings.append(f"test_command re-run exceeded {test_timeout}s; not verified (fail open)")
        except OSError as exc:
            res.warnings.append(f"test_command could not be started: {exc} (fail open)")
        res.test_seconds = round(time.monotonic() - started, 2)
    return res


# ── config, logging, handler glue ───────────────────────────────────────────

def _settings() -> dict:
    try:
        from hermes_cli.config import cfg_get, load_config
        node = cfg_get(load_config(), "kanban", "done_check", default=None)
    except Exception:
        node = None
    node = node if isinstance(node, dict) else {}
    mode = str(os.environ.get("HERMES_KANBAN_DONE_CHECK") or node.get("mode") or "enforce").lower()
    try:
        timeout = int(node.get("test_timeout_seconds") or DEFAULT_TEST_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_TEST_TIMEOUT
    return {"mode": mode if mode in ("enforce", "shadow", "off") else "enforce",
            "timeout": timeout, "jev": bool(node.get("jev", True))}


def log_dir(board: Optional[str] = None) -> Path:
    from hermes_cli import kanban_db as kb
    return kb.kanban_db_path(board).parent / "done_check"


def _append_jsonl(path: Path, row: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        logger.warning("done_check: could not append %s: %s", path, exc)


def gate_completion(kb, conn, task, tid: str, metadata: Optional[dict], *,
                    board: Optional[str] = None) -> Optional[CodeCheckResult]:
    """Run the code gate before ``complete_task``. Records a ``done_check`` event and a log row;
    raises :class:`DoneCheckRejected` when enforcing and the claim is false or unevidenced."""
    cfg = _settings()
    if cfg["mode"] == "off":
        return None
    try:
        res = run_code_check(metadata, workspace_path=getattr(task, "workspace_path", None),
                             cwd=os.getcwd(), test_timeout=cfg["timeout"])
    except Exception as exc:
        logger.warning("done_check crashed for %s: %s", tid, exc)
        res = CodeCheckResult(verdict="error", warnings=[f"checker crashed: {exc}"])
    enforced = cfg["mode"] == "enforce" and res.verdict == "block"
    row = {"ts": int(time.time()), "id": tid, "mode": cfg["mode"], "enforced": enforced,
           **res.as_dict()}
    _append_jsonl(log_dir(board) / "code.jsonl", row)
    try:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "done_check", {
                "layer": "code", "verdict": res.verdict, "enforced": enforced,
                "reasons": res.reasons[:5], "warnings": res.warnings[:5],
                "commits": res.commits[:10], "test_exit": res.test_exit})
    except Exception as exc:
        logger.warning("done_check: could not record event for %s: %s", tid, exc)
    if enforced:
        raise DoneCheckRejected(res)
    return res


def spawn_jev_shadow(tid: str, board: Optional[str], code: Optional[CodeCheckResult]) -> None:
    """Fire-and-forget: the Jev judge must never delay or fail a completion."""
    if not _settings()["jev"] or os.environ.get("HERMES_KANBAN_DONE_CHECK_JEV") == "0":
        return
    try:
        args = [sys.executable, "-m", "hermes_cli.kanban_done_check", "jev", tid,
                "--code", json.dumps(code.as_dict() if code else None)]
        if board:
            args += ["--board", board]
        subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True,
                         cwd=str(Path(__file__).resolve().parent.parent))
    except Exception as exc:
        logger.warning("done_check: could not spawn jev shadow for %s: %s", tid, exc)


# ── Jev shadow layer ────────────────────────────────────────────────────────

_CRITERIA_HEAD = re.compile(
    r"^\s*(?:#+\s*)?\**\s*(DONE WHEN|ACCEPTANCE(?: CRITERIA)?|SUCCESS CRITERIA|DEFINITION OF DONE|"
    r"CHECKS?|VERIFY|DELIVERABLES?)\b\s*\**\s*:?\s*(.*)$", re.IGNORECASE)
_ANY_HEAD = re.compile(r"^\s*(?:#+\s*\S|[A-Z][A-Z /&'-]{2,40}:)")


def _sentences(text: str) -> list[str]:
    text = re.sub(r"^\s*(?:[-*•]|\d+[.)]|\[[ x]\])\s*", "", text.strip())
    parts = re.split(r"(?<=[.;!?])\s+(?=[A-Z0-9(\"'])", text)
    return [p.strip(" ;") for p in parts if len(p.strip()) > 3]


def acceptance_criteria(body: str, limit: int = 12) -> list[str]:
    """Sentence-level criteria from the card's DONE WHEN / ACCEPTANCE sections. Falls back to
    the whole goal as one criterion so every card gets at least one question."""
    lines, crit, inside = (body or "").splitlines(), [], False
    for line in lines:
        head = _CRITERIA_HEAD.match(line)
        if head:
            inside = True
            if head.group(2).strip():
                crit += _sentences(head.group(2))
            continue
        if inside and line.strip() and _ANY_HEAD.match(line) and not re.match(r"^\s*([-*•]|\d+[.)])", line):
            inside = False
        if inside and line.strip():
            crit += _sentences(line)
    return crit[:limit] or ["The card's stated goal is achieved."]


def build_questions(criteria: list[str]) -> dict:
    qs = {}
    for n, text in enumerate(criteria, 1):
        qs[f"c{n}"] = {
            "type": "noul",
            "instructions": f"Does this evidence show criterion {n} is met? Criterion {n}: {text}",
            "criteria": {
                "true": ["The summary, metadata or code check shows this exact criterion was done "
                         "and checked (a cited commit, file, test result, URL or measurement)."],
                "false": ["The evidence only restates the criterion, says it is pending, deferred "
                          "or out of scope, or shows it failed.",
                          "The evidence is about a different criterion."]}}
    qs["all_met"] = {"type": "noul",
                     "instructions": "Does this evidence show every acceptance criterion on the card is met?"}
    qs["evidence_present"] = {"type": "noul",
                              "instructions": "Does the completion cite any concrete, checkable evidence "
                                              "(commit, file, test output, URL, measurement)?"}
    return qs


def build_state(task: dict, run: dict, code: Optional[dict]) -> dict:
    return {"card_id": task.get("id"), "title": task.get("title"), "assignee": task.get("assignee"),
            "card_body": (task.get("body") or "")[:12000],
            "completion_summary": (run.get("summary") or task.get("result") or "")[:4000],
            "completion_metadata": json.dumps(run.get("metadata") or {}, ensure_ascii=False)[:6000],
            "code_check": code}


def _jev_key() -> Optional[str]:
    key = (os.environ.get("TYPESAFE_API_KEY") or "").strip()
    if key:
        return key
    if sys.platform == "darwin" and os.path.exists("/usr/bin/security"):
        try:
            proc = subprocess.run(["/usr/bin/security", "find-generic-password", "-w", "-s",
                                   "Hermes TypeSafe API", "-a", "TYPESAFE_API_KEY"],
                                  capture_output=True, text=True, timeout=8, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    cred = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "jev" / "credentials"
    try:
        for line in cred.read_text(encoding="utf-8").splitlines():
            if line.startswith("TYPESAFE_API_KEY="):
                return line.split("=", 1)[1].strip() or None
    except OSError:
        return None
    return None


def jev_ask(state: dict, questions: dict, timeout: int = 60) -> dict:
    import urllib.request
    key = _jev_key()
    if not key:
        raise RuntimeError("TYPESAFE_API_KEY unavailable")
    body = json.dumps({"state": state, "model": os.environ.get("JEV_MODEL", "jev-latest"),
                       "questions": questions}, ensure_ascii=False).encode()
    req = urllib.request.Request(os.environ.get("JEV_URL", "https://api.typesafe.ai/v1/systemone"),
                                 body, {"Authorization": f"Bearer {key}",
                                        "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def run_jev_shadow(tid: str, board: Optional[str], code: Optional[dict], *, ask=jev_ask) -> dict:
    """One Jev request for one card; always logs a row (answers or the outage)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    row: dict[str, Any] = {"ts": int(time.time()), "id": tid, "layer": "jev"}
    try:
        conn = kbc.connect(board=board) if board else kbc.connect()
        try:
            task = kb.get_task(conn, tid)
            run = kb.latest_run(conn, tid)
        finally:
            conn.close()
        if task is None:
            raise LookupError(f"task {tid} not found")
        tdict = {"id": tid, "title": task.title, "assignee": task.assignee, "body": task.body,
                 "result": getattr(task, "result", None)}
        meta = getattr(run, "metadata", None) if run else None
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except ValueError:
                meta = {"raw": meta}
        rdict = {"summary": getattr(run, "summary", None) if run else None, "metadata": meta}
        criteria = acceptance_criteria(task.body or task.title)
        questions = build_questions(criteria)
        row.update(run_id=getattr(run, "id", None), criteria=criteria)
        out = ask(build_state(tdict, rdict, code), questions)
        row.update(status="ok", answers=out.get("answers", out))
    except Exception as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:300]}")
    _append_jsonl(log_dir(board) / "jev.jsonl", row)
    return row


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="kanban_done_check")
    sub = p.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jev", help="run the shadow Jev judge for one completed card")
    j.add_argument("task_id"); j.add_argument("--board"); j.add_argument("--code", default="null")
    c = sub.add_parser("check", help="dry-run the code gate on a metadata JSON file")
    c.add_argument("metadata"); c.add_argument("--workspace"); c.add_argument("--no-tests", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "jev":
        row = run_jev_shadow(a.task_id, a.board, json.loads(a.code))
        print(json.dumps({k: row.get(k) for k in ("id", "status", "error")}))
        return 0
    md = json.loads(Path(a.metadata).read_text(encoding="utf-8"))
    res = run_code_check(md, workspace_path=a.workspace, cwd=os.getcwd(), run_tests=not a.no_tests)
    print(json.dumps(res.as_dict(), indent=2))
    return 0 if res.verdict != "block" else 2


if __name__ == "__main__":
    raise SystemExit(main())
