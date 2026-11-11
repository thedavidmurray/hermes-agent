# Kanban frozen-contract pilot (inactive by default)

Implementation task: `t_adbc7dcc`. Independent release gate: `t_0090d2b9`.
Architecture: `claude-projects/docs/projects/kanban-health/spec-amendment-proposal-2026-11.md`.

**This is an isolated, opt-in implementation, not a deployed fleet guard.** Importing
`hermes_cli.kanban_contracts` or opening a normal board only registers SQLite
functions. It does not install tables/triggers, enroll cards, call a model, change
routing, start polling, or modify UI. Browser verification is not applicable: UI
files and behavior are unchanged. The dashboard's existing body UPDATE is covered
at its database sink and is exercised directly in the synthetic tests.

## Contract and trust boundary

- `Pilot.enroll` is an explicit owner operation; distinct owner, coordinator and
  independent verifier must not be current/past task workers. Enrollment validates
  the narrow grammar and explicitly receives an asset manifest (including `[]` as
  the declaration that there are no referenced verifier assets).
- The first `task_runs` INSERT freezes both protected sections **inside the same
  SQLite transaction**, before claim/run creation can return to dispatcher delivery.
  A later body edit in the claim-to-execution window cannot change that contract.
  Existing runs require a nonempty, owner-declared migration freeze point; the
  current body is frozen at migration, not falsely reconstructed as historical.
- Revisions preserve original body/hash, protected section values, before/after
  body/hash, previous revision, source actor/identity and authorization. The
  original freeze remains addressable after amendments and owner resets.
- Supported layouts are plain colon labels or Markdown headings, with exactly one
  nonempty VERIFICATION and ACCEPTANCE / ACCEPTANCE CRITERIA. Unknown headings,
  duplicate aliases, fences, HTML comments, compatibility Unicode and invisible
  formatting controls fail closed. This intentionally excludes some existing card
  layouts; normalize and review them **before enrollment**. Before first claim,
  attributed edits can repair a malformed body, but malformed claims roll back.
- Changed enrolled body writes require a **trusted controller-bound** actor,
  session and source. Unchanged body writes are allowed. Ordinary CLI/API writers
  have no authenticated controller identity and cannot edit enrolled bodies;
  they are denied, not silently attributed to a guessed worker. Non-enrolled
  cards on upgraded connections keep their old behavior.
- SQLite administrator/DDL/Python execution is outside the integrity boundary.
  `Pilot.actor` is an embedding API, **not authentication**. Do not expose actor
  selection or arbitrary SQL to workers. Provision actual process/ACL separation
  before a live pilot. This module cannot prove that an external session is fresh
  or that a supplied counterexample is semantically neutral; explicit independent
  verifier attestation and critic freshness/exposure declarations are retained.
- Each critic receives only `original_contract`, a line-oriented `minimal_diff`,
  and a neutral counterexample with exactly input/expected/observed fields.
  Worker identity, attempt log, task ID, comments, full body and implementation are
  not packet fields. An independent verifier must attest neutrality before packet
  access. Renaming a critic cannot reuse a recorded exposed proposer/verifier
  session; a decision session cannot be consumed twice. External delivery must
  use an actual isolated critic context, not this worker's conversation.
- Every decision requires separate boolean necessary/non_weakening/small verdicts.
  Any false verdict prevents application. No missing-tool exception exists.
  Coordinators cannot approve their own proposals or apply stale contracts.
  Proposal, attestation and decision replays are idempotent only for identical
  payloads; conflicting payloads are refused. Reapplying an already applied
  proposal is idempotent only while its revision is still current.
- Amendment application compares the nonprotected structure by parsed spans,
  preventing unrelated objective edits from hiding in a protected amendment.
  Non-small/weakening work requires independent owner reset with an approval
  reference. Reset appends a revision, retains the original, and labels prior
  checks `waived_not_passed`; it never turns prior checks into passes.
- Referenced verifier scripts/fixtures are absolute-path SHA-256 pins with a named
  independent verifier owner. Pins are checked at enrollment, claim and amendment
  application, and through `Pilot.check_assets(task_id)`. A verifier runner MUST
  check pins immediately before interpreting a result. Pinning does not provide
  filesystem isolation, eliminate TOCTOU, auto-discover dependencies or protect
  a mutable oracle from a worker with write access. Keep assets in independently
  owned immutable/read-only locations. Card protection alone is not full oracle
  integrity.
- Audit tables reject UPDATE, DELETE and REPLACE, including REPLACE through an
  alternate UNIQUE key (which bypasses DELETE triggers with SQLite defaults).
  Enrolled tasks cannot be deleted, renamed or replaced. The ID guard checks
  both source and destination: UPDATE OR REPLACE from an unenrolled ID onto an
  enrolled ID otherwise bypasses INSERT and DELETE guards. A real failing-before,
  passing-after fixture is saved in `kanban_contract_pilot_replace_red.txt`.
  Audit retention is part of this pilot's operational scope, not a global
  task-retention change.

## Source write-route inventory

Inventory is against the isolated implementation base and executable sinks, not
an assertion that arbitrary external SQLite administrators are contained.

| Surface | Route / sink | Pilot behavior |
|---|---|---|
| CLI body edit | `hermes_cli/kanban.py` -> `kanban_db.edit_task` -> UPDATE tasks | Persistent body trigger; missing identity denies changed enrolled body |
| CLI triage specify | `kanban.py` -> `kanban_db.specify_triage_task` | Same trigger; negative fixture invokes the real function |
| Agent auto-spec | `hermes_cli/kanban_specify.py` -> `specify_triage_task` | Same body sink; no special exemption |
| Dashboard PATCH | `plugins/kanban/dashboard/plugin_api.py::_patch_title_body` -> direct UPDATE tasks | Same persistent trigger even though it bypasses edit_task; negative fixture calls the actual helper |
| Task creation | `kanban_db.create_task` INSERT tasks | New card initially unenrolled; owner must enroll before first claim. Replacement of an enrolled ID denied |
| Dispatcher/manual claim | `kanban_db.claim_task` / `_insert_run` -> INSERT task_runs | Freeze trigger executes atomically before worker delivery |
| Begin/transition run paths | `kanban_db.begin_run` and other `_insert_run` callers | First run INSERT is authoritative, not subprocess start |
| Python/raw SQL | UPDATE tasks.body or INSERT task_runs | Registered functions + persistent triggers; unregistered old/raw writers fail closed |
| Pilot apply/reset | `Pilot.apply` / `Pilot.reset` -> UPDATE tasks | BEGIN IMMEDIATE + exact revision/body CAS + bounded hash-bound authorization, same audit trigger |
| Non-body updates/comments | Existing status, comments, assignment sinks | No change to those APIs; they do not authorize a contract mutation |

**Compatibility hazard:** SQLite may resolve trigger functions before evaluating
an unenrolled-row WHEN condition. After explicit installation, an **unregistered
old/raw connection may fail writes even for an unenrolled card on that board**.
Therefore use a dedicated pilot board and upgrade/register *all* its writers before
installation. Do not install on the shared fleet board. Failure is closed, not a
promise of board-wide backward compatibility for old binaries.

## Reproduce verification (offline synthetic fixtures)

From the isolated worktree, use the account's existing test interpreter:

```sh
env -u HERMES_HOME -u HERMES_PROFILE -u HERMES_DELEGATED_CHILD_CONTEXT \
  HERMES_PYTHON=/Users/djm/.hermes/hermes-agent/venv/bin/python \
  scripts/run_tests.sh --jobs 1 tests/hermes_cli/test_kanban_contracts.py \
  -q -p no:cacheprovider \
  --basetemp=/Users/djm/.hermes/profiles/kilo/cache/scratch/t_adbc7dcc-verifier
```

The repository runner launches a process per file. Use `--jobs 1` when passing one
explicit basetemp to several files: parallel pytest processes can delete each
other's shared basetemp. This is a harness setup issue, not a contract verdict.
The regression command and real output are retained in
`tests/hermes_cli/kanban_contract_pilot_results.txt`.

A pre-existing macOS baseline failure is
`test_kanban_db.py::test_infrastructure_spawn_refusal_never_charges_the_card`
(systemd-boundary expectation). It was reproduced with the *entire tracked code
integration removed* and `git diff --exit-code -- hermes_cli/kanban_db_connect.py`
clean before running the baseline. The broad regression reports this explicitly;
its separate isolated rerun excludes only that named test. Platform skips remain
skips, never passes. Independent verification should assess this limitation.

## Scoped activation procedure (NOT executed)

1. Wait for `t_0090d2b9` to review the exact commit and independently rerun tests.
   Obtain scoped owner authorization naming the dedicated pilot board/card IDs,
   controllers, verifier-owned assets, time window and rollback owner. The task
   authorizes implementation only, not live installation/enrollment.
2. Integrate the approved commit via the normal reviewed merge lane. Stop writers
   to the dedicated board. Back up that board using SQLite's backup API; retain
   locally with restrictive permissions, never commit/upload the DB or comments.
   Record the file SHA-256 and backup/restore command in private ops evidence.
3. Check every writer uses the upgraded `kanban_db_connect` registration, and
   review the grammar and complete independent oracle manifest. Do not use the
   shared live board as a synthetic fixture. No UI rollout is required.
4. A trusted local controller (not a worker-selected identity) opens the exact
   authorized board connection, then invokes `install(conn)` outside a transaction.
   Instantiate `Pilot(conn)`. Under `pilot.actor(owner, owner_session, source)`,
   invoke `pilot.enroll(task_id, owner=..., coordinator=..., verifier=...,
   assets=[...], migration=...)`. Do not guess a migration point or asset list.
5. Permit a normal claim. Read back `pilot.original(task_id)` and its hash/actor/
   freeze_point before delivery. Attributed unchanged/nonprotected writes can be
   exercised via the controller; protected direct edits must fail.
6. For a repair, the proposing actor calls `propose` with current revision,
   idempotency key and minimal counterexample. The independent verifier records
   `attest`; deliver only `packet` to a fresh critic. Bind that critic's actual
   actor/session to `decide`, with three verdicts and exposure/freshness. Only the
   independent coordinator calls `apply`. Weakening/non-small changes instead
   need independent owner `reset` with explicit approval reference and reviewed
   assets; prior checks are waived, not passed.
7. Read back revision/body and `metrics()`. No model endpoint or fallback is
   supplied by this module: use an existing authorized critic lane or a human,
   never introduce a paid fallback as a response to a missing tool.

## Rollback (NOT executed)

Before any live rollback, stop dedicated-board writers. Preferred rollback is to
restore the pre-pilot SQLite backup into the exact dedicated board path while all
connections are closed, then verify integrity and expected original card hashes
before reopening writers. This intentionally discards pilot events after backup;
retain a private post-pilot backup for audit first. Never overwrite the shared
board or restore over open WAL connections. No background process/config/model
change needs undoing.

If audit retention requires keeping the active DB, an owner-approved scoped
administrative rollback can remove only the five task-facing triggers:
`contract_body_guard`, `contract_run_freeze`, `contract_no_task_delete`,
`contract_no_task_replace`, `contract_no_task_rename`. Retain all six contract
 tables and their append-only guards as historical data; explicitly record that
**enforcement is now disabled**. Do not claim a per-card opt-out by deleting policy
rows (append-only by design), and do not remove only helper registration while
leaving active triggers: that creates write failures rather than a safe rollback.

## Pilot measurements and limitations

`Pilot.metrics()` returns enrolled/frozen cards; proposals/proposal_cards;
proposal_frequency_per_frozen_card; verdicts and three-boolean verdict_distribution;
mean_review_latency_seconds; coverage_loss_rejections (explicit critic
non_weakening=false); and applications. Audit records retain timestamps and
identity/exposure. Direct SQL rejection frequency is not persisted because the
rejecting transaction rolls back; collect sanitized controller error counters if
that additional denominator is needed. No live incidence is inferred from these
fixtures, and no pilot means unknown incidence, not zero weakening.

The existing baseline DB and raw comments are not implementation artifacts.
Only source, synthetic tests/results and this runbook are versioned.
