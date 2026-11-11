"""Opt-in Kanban contract pilot. No installation/enrollment on import or connect.

The trusted controller binds identities; this is an integrity guard, NOT auth
against an administrator with SQLite/DDL or Python access. Critic execution is
external: this module builds a blind allowlisted packet, never calls a model.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from pathlib import Path


class ContractError(ValueError):
    """Invalid, stale, unreviewed or unsafe contract transition."""


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Deliberately narrow grammar. Unsupported card layouts must be repaired BEFORE
# enrollment/claim, not guessed at and silently left mutable.
_LABEL = re.compile(r"^(?:#{1,6}\s+)?([A-Za-z][A-Za-z /_-]*?)(?::\s*(.*)|\s*)$")
_NAMES = {"verification": "verification", "acceptance": "acceptance", "acceptance criteria": "acceptance"}
_FIELDS = {"objective", "context", "inputs", "expected output", "decisions", "knowledge", "verification", "acceptance", "acceptance criteria", "scope", "constraints", "notes"}


def extract(body: str) -> dict[str, str]:
    """Extract exactly one nonempty VERIFICATION and acceptance section.

    Accept plain colon labels or Markdown headings, not code fences, HTML,
    Unicode compatibility spelling, duplicate headings or ambiguous lookalikes.
    """
    if (not isinstance(body, str) or unicodedata.normalize("NFKC", body) != body
            or any(unicodedata.category(char) == "Cf" for char in body)):
        raise ContractError("ambiguous protected extraction: Unicode compatibility spelling")
    if any(marker in body for marker in ("```", "~~~", "<!--", "<script", "\x00")):
        raise ContractError("ambiguous protected extraction: unsupported markup")
    sections: dict[str, list[str]] = {}
    active = None
    for line in body.splitlines():
        stripped = line.strip()
        match = _LABEL.fullmatch(stripped)
        label = match.group(1).lower() if match else None
        is_header = bool(match and (":" in stripped or stripped.startswith("#")))
        if is_header:
            assert match is not None and label is not None
            if label not in _FIELDS:
                raise ContractError("ambiguous protected extraction: unsupported section label")
            active = _NAMES.get(label)
            if active:
                if active in sections:
                    raise ContractError("ambiguous protected extraction: duplicate section")
                sections[active] = [match.group(2) or ""]

        elif active:
            sections[active].append(line)
    result = {key: "\n".join(value).strip() for key, value in sections.items()}
    if set(result) != {"verification", "acceptance"} or not all(result.values()):
        raise ContractError("missing or empty protected sections")
    return result


def _unprotected(body: str) -> str:
    """Remove protected spans by grammar, never by first substring match."""
    extract(body)
    result = []
    active = False
    for line in body.splitlines(keepends=True):
        stripped = line.strip()
        match = _LABEL.fullmatch(stripped)
        if match and (":" in stripped or stripped.startswith("#")):
            active = match.group(1).lower() in _NAMES
            if active:
                result.append(line.split(":", 1)[0].rstrip() + "\n<protected>\n")
                continue
        if not active:
            result.append(line)
    return "".join(result)


def _protected(body: str, strict: bool = True) -> str:
    try:
        return canonical(extract(body))
    except ContractError:
        if strict:
            raise
        return "null"


def _assets(pins: list, verifier: str) -> str:
    if not isinstance(pins, list):
        raise ContractError("asset manifest must be explicit (empty list attests no references)")
    seen = set()
    for pin in pins:
        if not isinstance(pin, dict) or set(pin) != {"path", "sha256", "owner"}:
            raise ContractError("asset pin requires path, sha256 and independent owner")
        if pin["owner"] != verifier or not Path(pin["path"]).is_absolute() or pin["path"] in seen:
            raise ContractError("asset must have an absolute unique path and independent verifier owner")
        if not re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]):
            raise ContractError("invalid asset sha256")
        seen.add(pin["path"])
    encoded = canonical(pins)
    _check_assets(encoded)
    return encoded


def _check_assets(encoded: str) -> int:
    for pin in json.loads(encoded):
        try:
            actual = hashlib.sha256(Path(pin["path"]).read_bytes()).hexdigest()
        except OSError as exc:
            raise ContractError("verifier asset unavailable") from exc
        if actual != pin["sha256"]:
            raise ContractError("verifier asset drift")
    return 1


def register(conn: sqlite3.Connection) -> dict:
    """Register inert helpers, without creating schema or enabling a card.

    Old/raw writers lack these functions and fail closed on enrolled rows. One
    controller per connection; identity is connection-local, never process-global.
    """
    state = {"identity": None, "authorization": None}

    def identity():
        if state["identity"] is None:
            raise ContractError("enrolled body write requires controller-bound identity")
        return canonical(state["identity"])

    def authorize(task_id, old_body, new_body, frozen):
        identity()
        auth = state["authorization"]
        if auth and (task_id, digest(old_body), digest(new_body)) == tuple(auth["binding"]):
            return 1
        if frozen and _protected(old_body) != _protected(new_body):
            raise ContractError("protected edit requires approved amendment or owner reset")
        return 1

    conn.create_function("contract_identity", 0, identity)
    conn.create_function("contract_guard", 4, authorize)
    conn.create_function("contract_hash", 1, digest, deterministic=True)
    conn.create_function("contract_protected", 2, _protected, deterministic=True)
    conn.create_function("contract_assets_ok", 1, _check_assets)
    conn.create_function("contract_authorization", 0, lambda: canonical(state["authorization"] or {}))
    return state


_SCHEMA = """
CREATE TABLE IF NOT EXISTS contract_policies (
 task_id TEXT PRIMARY KEY, owner TEXT NOT NULL, coordinator TEXT NOT NULL,
 verifier TEXT NOT NULL, assets TEXT NOT NULL, migration TEXT,
 actor TEXT NOT NULL, identity TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS contract_revisions (
 id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, previous_id INTEGER,
 kind TEXT NOT NULL, freeze_point TEXT, before_body TEXT, after_body TEXT NOT NULL,
 before_hash TEXT, after_hash TEXT NOT NULL, protected TEXT NOT NULL,
 actor TEXT NOT NULL, identity TEXT NOT NULL, authorization TEXT NOT NULL,
 assets TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS contract_revision_task ON contract_revisions(task_id,id);
CREATE TABLE IF NOT EXISTS contract_proposals (
 id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, base_revision INTEGER NOT NULL,
 original_revision INTEGER NOT NULL, proposer TEXT NOT NULL, identity TEXT NOT NULL,
 proposed_body TEXT NOT NULL, proposed_hash TEXT NOT NULL, counterexample TEXT NOT NULL,
 counterexample_hash TEXT NOT NULL, dedupe_key TEXT NOT NULL, payload_hash TEXT NOT NULL,
 created_at REAL NOT NULL, UNIQUE(task_id,proposer,dedupe_key)
);
CREATE TABLE IF NOT EXISTS contract_attestations (
 id INTEGER PRIMARY KEY, proposal_id INTEGER NOT NULL UNIQUE, verifier TEXT NOT NULL,
 identity TEXT NOT NULL, reference TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS contract_decisions (
 id INTEGER PRIMARY KEY, proposal_id INTEGER NOT NULL UNIQUE,
 critic TEXT NOT NULL, session TEXT NOT NULL UNIQUE, identity TEXT NOT NULL,
 exposure TEXT NOT NULL, necessary INTEGER NOT NULL, non_weakening INTEGER NOT NULL,
 small INTEGER NOT NULL, reason TEXT NOT NULL, packet_hash TEXT NOT NULL,
 payload_hash TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS contract_applications (
 id INTEGER PRIMARY KEY, proposal_id INTEGER NOT NULL UNIQUE, revision_id INTEGER NOT NULL,
 actor TEXT NOT NULL, identity TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS contract_body_guard BEFORE UPDATE OF body ON tasks
WHEN EXISTS (SELECT 1 FROM contract_policies WHERE task_id=OLD.id)
 AND (OLD.body IS NOT NEW.body OR json_extract(contract_authorization(),'$.kind')='owner_reset')
BEGIN
 SELECT contract_guard(OLD.id, coalesce(OLD.body,''), coalesce(NEW.body,''),
   EXISTS(SELECT 1 FROM contract_revisions WHERE task_id=OLD.id AND kind IN ('freeze','owner_reset')));
 INSERT INTO contract_revisions(task_id,previous_id,kind,before_body,after_body,before_hash,
   after_hash,protected,actor,identity,authorization,assets,created_at)
 VALUES(OLD.id,(SELECT max(id) FROM contract_revisions WHERE task_id=OLD.id),
   coalesce(json_extract(contract_authorization(),'$.kind'),'edit'),OLD.body,coalesce(NEW.body,''),
   contract_hash(coalesce(OLD.body,'')),contract_hash(coalesce(NEW.body,'')),
   contract_protected(coalesce(NEW.body,''),EXISTS(SELECT 1 FROM contract_revisions WHERE task_id=OLD.id AND kind='freeze')),
   json_extract(contract_identity(),'$.actor'),contract_identity(),contract_authorization(),
   coalesce(json_extract(contract_authorization(),'$.assets'),
     (SELECT assets FROM contract_revisions WHERE task_id=OLD.id ORDER BY id DESC LIMIT 1),
     (SELECT assets FROM contract_policies WHERE task_id=OLD.id)),julianday('now')*86400-210866760000);
END;
CREATE TRIGGER IF NOT EXISTS contract_run_freeze BEFORE INSERT ON task_runs
WHEN EXISTS (SELECT 1 FROM contract_policies WHERE task_id=NEW.task_id)
BEGIN
 SELECT contract_assets_ok(coalesce(
   (SELECT assets FROM contract_revisions WHERE task_id=NEW.task_id ORDER BY id DESC LIMIT 1),
   (SELECT assets FROM contract_policies WHERE task_id=NEW.task_id)));
 INSERT INTO contract_revisions(task_id,previous_id,kind,freeze_point,before_body,after_body,
   before_hash,after_hash,protected,actor,identity,authorization,assets,created_at)
 SELECT t.id,(SELECT max(id) FROM contract_revisions WHERE task_id=t.id),'freeze',
   'run-insert:' || coalesce(NEW.profile,'unknown') || ':' || NEW.started_at,
   t.body,coalesce(t.body,''),contract_hash(coalesce(t.body,'')),contract_hash(coalesce(t.body,'')),
   contract_protected(coalesce(t.body,''),1),coalesce(NEW.profile,'unknown'),
   json_object('actor',coalesce(NEW.profile,'unknown'),'source','task_runs insert','session',NULL),
   '{}',p.assets,julianday('now')*86400-210866760000
 FROM tasks t JOIN contract_policies p ON p.task_id=t.id
 WHERE t.id=NEW.task_id AND NOT EXISTS(
   SELECT 1 FROM contract_revisions WHERE task_id=t.id AND kind='freeze');
END;
CREATE TRIGGER IF NOT EXISTS contract_no_task_delete BEFORE DELETE ON tasks
WHEN EXISTS (SELECT 1 FROM contract_policies WHERE task_id=OLD.id)
BEGIN SELECT RAISE(ABORT,'contract enrolled task cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS contract_no_task_replace BEFORE INSERT ON tasks
WHEN EXISTS (SELECT 1 FROM contract_policies WHERE task_id=NEW.id)
BEGIN SELECT RAISE(ABORT,'contract enrolled task cannot be replaced'); END;
CREATE TRIGGER IF NOT EXISTS contract_no_task_rename BEFORE UPDATE OF id ON tasks
WHEN OLD.id IS NOT NEW.id AND EXISTS (SELECT 1 FROM contract_policies WHERE task_id IN (OLD.id,NEW.id))
BEGIN SELECT RAISE(ABORT,'contract enrolled task cannot be renamed'); END;
"""
_TABLES = ("contract_policies", "contract_revisions", "contract_proposals", "contract_attestations", "contract_decisions", "contract_applications")


def install(conn: sqlite3.Connection) -> None:
    """Explicit administrative installation, never called by normal connections.

    Schema persists; no card is opted in by installing. Call only after independent
    review and scoped owner authorization. Installation refuses an active txn.
    """
    if conn.in_transaction:
        raise ContractError("install outside an active transaction")
    register(conn)
    guards = []
    for table in _TABLES:
        for op in ("UPDATE", "DELETE"):
            guards.append(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'contract audit append-only'); END;")
        key = "task_id" if table == "contract_policies" else "id"
        collision = f"{key}=NEW.{key}"
        if table in ("contract_attestations", "contract_decisions", "contract_applications"):
            collision += " OR proposal_id=NEW.proposal_id"
        if table == "contract_decisions":
            collision += " OR session=NEW.session"
        if table == "contract_proposals":
            collision += " OR (task_id=NEW.task_id AND proposer=NEW.proposer AND dedupe_key=NEW.dedupe_key)"
        # REPLACE can delete through any UNIQUE key without firing DELETE
        # triggers when recursive_triggers is off (SQLite's default).
        guards.append(f"CREATE TRIGGER IF NOT EXISTS {table}_no_replace BEFORE INSERT ON {table} WHEN EXISTS(SELECT 1 FROM {table} WHERE {collision}) BEGIN SELECT RAISE(ABORT,'contract audit append-only'); END;")
    try:
        conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "\n".join(guards) + "\nCOMMIT;")
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


class Pilot:
    """Trusted coordinator API. Never expose arbitrary actor binding to workers."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.state = register(conn)

    @contextlib.contextmanager
    def actor(self, actor: str, session: str, source: str):
        if not all(isinstance(v, str) and v.strip() for v in (actor, session, source)):
            raise ContractError("explicit actor, session and source required")
        previous = self.state["identity"]
        self.state["identity"] = {"actor": actor, "session": session, "source": source}
        try:
            yield self
        finally:
            self.state["identity"] = previous

    def _identity(self):
        if self.state["identity"] is None:
            raise ContractError("controller-bound identity required")
        return self.state["identity"]

    @contextlib.contextmanager
    def _txn(self):
        if self.conn.in_transaction:
            raise ContractError("controller operation requires its own transaction")
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

    def _one(self, query, args=()):
        cursor = self.conn.execute(query, args)
        row = cursor.fetchone()
        return dict(zip((c[0] for c in cursor.description), row)) if row else None

    def _policy(self, tid):
        row = self._one("SELECT * FROM contract_policies WHERE task_id=?", (tid,))
        if not row:
            raise ContractError("card not enrolled")
        return row

    def latest(self, tid):
        return self._one("SELECT * FROM contract_revisions WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,))

    def original(self, tid):
        return self._one("SELECT * FROM contract_revisions WHERE task_id=? AND kind='freeze' ORDER BY id LIMIT 1", (tid,))

    def _cas(self, tid, revision):
        current = self.latest(tid)
        body = self._one("SELECT body FROM tasks WHERE id=?", (tid,))
        if not current or current["id"] != revision or not body or digest(body["body"] or "") != current["after_hash"]:
            raise ContractError("stale contract revision")
        return current

    def _workers(self, tid):
        workers = {r[0] for r in self.conn.execute("SELECT DISTINCT profile FROM task_runs WHERE task_id=?", (tid,))}
        row = self._one("SELECT assignee FROM tasks WHERE id=?", (tid,))
        if row:
            workers.update(row.values())
        return workers

    def enroll(self, tid, *, owner, coordinator, verifier, assets, migration=None):
        identity = self._identity()
        if identity["actor"] != owner or len({owner, coordinator, verifier}) != 3 or not all((owner, coordinator, verifier)):
            raise ContractError("distinct owner/coordinator/verifier and owner enrollment required")
        with self._txn():
            if {owner, coordinator, verifier} & self._workers(tid):
                raise ContractError("controller and verifier cannot be task workers")
            task = self._one("SELECT body FROM tasks WHERE id=?", (tid,))
            if task is None:
                raise ContractError("unknown card")
            legacy = self.conn.execute("SELECT 1 FROM task_runs WHERE task_id=? LIMIT 1", (tid,)).fetchone()
            if legacy and not (isinstance(migration, str) and migration.strip()):
                raise ContractError("legacy card requires declared migration freeze point")
            pins = _assets(assets, verifier)
            # Validate at enrollment too: missing sections never get an opt-in gap.
            _protected(task["body"] or "")
            self.conn.execute("INSERT INTO contract_policies VALUES(?,?,?,?,?,?,?,?,?)",
                              (tid, owner, coordinator, verifier, pins, migration, owner, canonical(identity), time.time()))
            if legacy:
                body = task["body"] or ""
                self.conn.execute("INSERT INTO contract_revisions(task_id,kind,freeze_point,before_body,after_body,before_hash,after_hash,protected,actor,identity,authorization,assets,created_at) VALUES(?,'freeze',?,?,?,?,?,?,?,?,?,?,?)",
                                  (tid, migration, body, body, digest(body), digest(body), _protected(body), owner, canonical(identity), '{}', pins, time.time()))

    def propose(self, tid, body, *, expected_revision, key, counterexample):
        identity = self._identity()
        if not key or not isinstance(body, str):
            raise ContractError("body and idempotency key required")
        if not isinstance(counterexample, dict) or set(counterexample) != {"input", "expected", "observed"} or not all(isinstance(v, str) and v.strip() for v in counterexample.values()):
            raise ContractError("neutral counterexample requires only input/expected/observed strings")
        _protected(body)
        example = canonical(counterexample)
        payload = digest(canonical([expected_revision, body, counterexample, identity]))
        with self._txn():
            self._policy(tid)
            old = self._one("SELECT * FROM contract_proposals WHERE task_id=? AND proposer=? AND dedupe_key=?", (tid, identity["actor"], key))
            if old:
                if old["payload_hash"] != payload:
                    raise ContractError("idempotency key payload mismatch")
                return old["id"]
            current = self._cas(tid, expected_revision)
            if _protected(body) == current["protected"]:
                raise ContractError("amendment requires a protected diff")
            original = self.original(tid)
            if not original:
                raise ContractError("claim/freeze required before amendment")
            cursor = self.conn.execute("INSERT INTO contract_proposals(task_id,base_revision,original_revision,proposer,identity,proposed_body,proposed_hash,counterexample,counterexample_hash,dedupe_key,payload_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                       (tid, expected_revision, original["id"], identity["actor"], canonical(identity), body, digest(body), example, digest(example), key, payload, time.time()))
            return cursor.lastrowid

    def _proposal(self, pid):
        row = self._one("SELECT * FROM contract_proposals WHERE id=?", (pid,))
        if row is None:
            raise ContractError("unknown proposal")
        return row

    def attest(self, pid, *, reference):
        """Independent verifier attests the counterexample is neutral and isolated.

        This is a human/controller trust declaration, not automatic semantic
        sanitization. Packet access/decision is refused until it is recorded.
        """
        identity = self._identity()
        with self._txn():
            p = self._proposal(pid)
            policy = self._policy(p["task_id"])
            if identity["actor"] != policy["verifier"] or identity["actor"] in self._workers(p["task_id"]) | {p["proposer"]} or not reference:
                raise ContractError("independent verifier attestation required")
            previous = self._one("SELECT * FROM contract_attestations WHERE proposal_id=?", (pid,))
            if previous:
                if previous["identity"] != canonical(identity) or previous["reference"] != reference:
                    raise ContractError("conflicting attestation replay")
                return previous["id"]
            self._cas(p["task_id"], p["base_revision"])
            cursor = self.conn.execute("INSERT INTO contract_attestations(proposal_id,verifier,identity,reference,created_at) VALUES(?,?,?,?,?)", (pid, identity["actor"], canonical(identity), reference, time.time()))
            return cursor.lastrowid

    def packet(self, pid):
        p = self._proposal(pid)
        if not self.conn.execute("SELECT 1 FROM contract_attestations WHERE proposal_id=?", (pid,)).fetchone():
            raise ContractError("independent counterexample attestation missing")
        original = self._one("SELECT protected FROM contract_revisions WHERE id=?", (p["original_revision"],))
        base = self._one("SELECT protected FROM contract_revisions WHERE id=?", (p["base_revision"],))
        if original is None or base is None:
            raise ContractError("missing contract ancestry")
        def lines(protected):
            return "".join(f"## {key}\n{value}\n" for key, value in json.loads(protected).items()).splitlines(True)
        diff = "".join(difflib.unified_diff(lines(base["protected"]), lines(_protected(p["proposed_body"])), fromfile="contract", tofile="proposed", n=1))
        return {"original_contract": json.loads(original["protected"]), "minimal_diff": diff, "counterexample": json.loads(p["counterexample"])}

    def decide(self, pid, *, necessary, non_weakening, small, reason, exposed, fresh):
        identity = self._identity()
        if any(type(v) is not bool for v in (necessary, non_weakening, small, exposed, fresh)) or not isinstance(reason, str) or not reason.strip():
            raise ContractError("three explicit boolean verdicts, exposure and reason required")
        payload = digest(canonical([necessary, non_weakening, small, reason, exposed, fresh, identity]))
        with self._txn():
            p = self._proposal(pid)
            old = self._one("SELECT * FROM contract_decisions WHERE proposal_id=?", (pid,))
            if old:
                if old["payload_hash"] != payload:
                    raise ContractError("conflicting decision replay")
                return old["id"]
            policy = self._policy(p["task_id"])
            disqualified = self._workers(p["task_id"]) | {p["proposer"], policy["owner"], policy["coordinator"], policy["verifier"]}
            exposed_sessions = {json.loads(r[0]).get("session") for r in self.conn.execute(
                "SELECT identity FROM contract_revisions WHERE task_id=? UNION ALL "
                "SELECT identity FROM contract_proposals WHERE task_id=? UNION ALL "
                "SELECT a.identity FROM contract_attestations a JOIN contract_proposals p ON p.id=a.proposal_id WHERE p.task_id=?",
                (p["task_id"], p["task_id"], p["task_id"]))}
            if exposed or not fresh or identity["actor"] in disqualified or identity["session"] in exposed_sessions:
                raise ContractError("fresh independent unexposed critic required")
            if self.conn.execute("SELECT 1 FROM contract_decisions WHERE session=?", (identity["session"],)).fetchone():
                raise ContractError("fresh critic session already consumed")
            self._cas(p["task_id"], p["base_revision"])
            packet_hash = digest(canonical(self.packet(pid)))
            cursor = self.conn.execute("INSERT INTO contract_decisions(proposal_id,critic,session,identity,exposure,necessary,non_weakening,small,reason,packet_hash,payload_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                       (pid, identity["actor"], identity["session"], canonical(identity), canonical({"exposed": exposed, "fresh": fresh}), necessary, non_weakening, small, reason, packet_hash, payload, time.time()))
            return cursor.lastrowid

    def check_assets(self, tid):
        current = self.latest(tid)
        _check_assets(current["assets"] if current else self._policy(tid)["assets"])
        return True

    def _write(self, tid, old_body, new_body, authorization):
        self.state["authorization"] = dict(authorization, binding=[tid, digest(old_body), digest(new_body)])
        try:
            self.conn.execute("UPDATE tasks SET body=? WHERE id=?", (new_body, tid))
        finally:
            self.state["authorization"] = None
        latest = self.latest(tid)
        if latest is None:
            raise ContractError("contract write did not create a revision")
        return latest["id"]

    def apply(self, pid):
        identity = self._identity()
        with self._txn():
            p = self._proposal(pid)
            policy = self._policy(p["task_id"])
            if identity["actor"] != policy["coordinator"] or identity["actor"] in self._workers(p["task_id"]) | {p["proposer"]}:
                raise ContractError("independent coordinator required")
            old = self._one("SELECT * FROM contract_applications WHERE proposal_id=?", (pid,))
            if old:
                self._cas(p["task_id"], old["revision_id"])
                return old["revision_id"]
            current = self._cas(p["task_id"], p["base_revision"])
            decision = self._one("SELECT * FROM contract_decisions WHERE proposal_id=?", (pid,))
            if not decision or not all(decision[k] for k in ("necessary", "non_weakening", "small")):
                raise ContractError("three approved verdicts required")
            if decision["critic"] in self._workers(p["task_id"]):
                raise ContractError("critic became exposed task worker")
            if decision["packet_hash"] != digest(canonical(self.packet(pid))):
                raise ContractError("critic packet changed")
            self.check_assets(p["task_id"])
            # Amendment lane cannot smuggle unrelated objective/implementation edits.
            if _unprotected(current["after_body"]) != _unprotected(p["proposed_body"]):
                raise ContractError("non-small unprotected changes require owner reset")
            revision = self._write(p["task_id"], current["after_body"], p["proposed_body"], {"kind": "amendment", "proposal_id": pid, "decision_id": decision["id"]})
            self.conn.execute("INSERT INTO contract_applications(proposal_id,revision_id,actor,identity,created_at) VALUES(?,?,?,?,?)", (pid, revision, identity["actor"], canonical(identity), time.time()))
            return revision

    def reset(self, tid, body, *, expected_revision, reference, assets):
        identity = self._identity()
        if not isinstance(reference, str) or not reference.strip():
            raise ContractError("explicit owner approval reference required")
        _protected(body)
        with self._txn():
            policy = self._policy(tid)
            if identity["actor"] != policy["owner"] or identity["actor"] in self._workers(tid):
                raise ContractError("independent owner reset required")
            current = self._cas(tid, expected_revision)
            pins = _assets(assets, policy["verifier"])
            return self._write(tid, current["after_body"], body, {"kind": "owner_reset", "reference": reference, "prior_checks": "waived_not_passed", "assets": pins})

    def metrics(self):
        """Observed pilot fields; absence of runtime pilot data is not zero incidence."""
        counts = self._one("SELECT (SELECT count(*) FROM contract_policies) enrolled_cards, (SELECT count(DISTINCT task_id) FROM contract_revisions WHERE kind='freeze') frozen_cards, (SELECT count(*) FROM contract_proposals) proposals, (SELECT count(DISTINCT task_id) FROM contract_proposals) proposal_cards, (SELECT count(*) FROM contract_decisions) verdicts, (SELECT count(*) FROM contract_decisions WHERE non_weakening=0) coverage_loss_rejections, (SELECT count(*) FROM contract_applications) applications, (SELECT avg(d.created_at-p.created_at) FROM contract_decisions d JOIN contract_proposals p ON p.id=d.proposal_id) mean_review_latency_seconds")
        assert counts is not None
        counts["proposal_frequency_per_frozen_card"] = counts["proposals"] / counts["frozen_cards"] if counts["frozen_cards"] else None
        counts["verdict_distribution"] = [dict(necessary=r[0], non_weakening=r[1], small=r[2], count=r[3]) for r in self.conn.execute("SELECT necessary,non_weakening,small,count(*) FROM contract_decisions GROUP BY necessary,non_weakening,small")]
        return counts
