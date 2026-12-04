# Gap 2: run step checkpoints and supervised resume

Status: design, not implemented. Flag: `kanban.durable_steps` (config.yaml, default `false`).
Depends on Gap 1 (`replay_class`) only for tool classification; ships safely before it.

## 0. Today, and the gap

- A dispatcher claim opens a `task_runs` row (`kanban_db.py:_claim_and_open_run`). `_default_spawn` starts
  `kanban_worker_client`, which submits `{board, task_id, run_id, claim_lock}` to the assignee's gateway
  (`kanban_worker_client.py:_submit` → `kanban.run`). `gateway/session_kanban.py:run_task` creates a **new
  session per run** (its `request_id` is `kanban:[board, task, run_id]`), writes `owner_admitted
  {db, session_id}`, and `bind_worker_context` sets the `HERMES_KANBAN_*` env in the private exec.
- The transcript is already checkpointed per step in the owner's SessionDB (`state.db`): the assistant
  tool-call row is flushed before tools run (`agent/turn_tool_round.py:run_tool_round`) and each tool
  result is flushed as it lands (`agent/tool_executor.py:_commit_tool_result` →
  `_flush_session_db_after_tool_progress`).
- A crash goes through `kanban_db_dispatch.py:_reclaim_dead_workers` (run closes `crashed`, card back to
  `ready`/`review`) and then `_account_crashes` → `_record_task_failure` (`consecutive_failures += 1`).
  Timeouts (`enforce_max_runtime`) and stale claims (`release_stale_claims`) also call
  `_record_task_failure`. The next claim starts a fresh run with an **empty** session, so all progress is
  lost, and the board has no record of which side effects already happened.

Gap 2 adds a step log to the board (which steps ran, under which claim, and where each output is) and a
dispatcher-supervised resume that rebuilds the transcript from that log, instead of re-running work.

## 1. Schema: `run_steps` (kanban.db)

| column | type | meaning |
|---|---|---|
| `id` | INTEGER PK AUTOINCREMENT | |
| `run_id` | INTEGER NOT NULL | `task_runs.id` |
| `task_id` | TEXT NOT NULL | denormalized for per-card reads and deletes |
| `seq` | INTEGER NOT NULL | 1-based order within the run, `MAX(seq)+1` assigned inside the write txn |
| `step_key` | TEXT NOT NULL | identity of the step within the run: `tool:<tool_call_id>`, `llm:<api_call_count>`, `artifact:<task_attachments.id>` |
| `kind` | TEXT NOT NULL CHECK IN (`tool_call`,`llm_turn`,`artifact`) | |
| `tool_name` | TEXT | canonical tool name (`tool_call` only) |
| `input_hash` | TEXT NOT NULL | sha256 hex, see §2 |
| `output_ref` | TEXT | NULL while `started`. A pointer, never a blob (§1a) |
| `replay_class` | TEXT NOT NULL CHECK IN (`safe`,`unsafe`) | resolved **once, at `started`**, and never reinterpreted |
| `status` | TEXT NOT NULL CHECK IN (`started`,`completed`) | a tool error result is still `completed` (it has an output) |
| `claim_lock` | TEXT NOT NULL | the lease the row was written under |
| `created_at` / `completed_at` | INTEGER NOT NULL / INTEGER | epoch seconds |

Constraints and indexes: `UNIQUE(run_id, seq)` (this also indexes run reads), `UNIQUE(run_id, step_key)`
(makes `begin` idempotent across in-run retries and gateway restarts), and
`CREATE INDEX idx_run_steps_task ON run_steps(task_id, run_id)`.

New `task_runs` columns: `checkpointing INTEGER NOT NULL DEFAULT 0` (the dispatcher stamps 1 at claim when
the flag is on, so the dispatcher is the only authority on the flag) and `resume_of_run_id INTEGER` (the
source run of a supervised resume, else NULL).

**1a. Where outputs live.** `tool_call` and `llm_turn` outputs are the transcript rows that are already
durable in the assignee profile's `state.db`. `output_ref = "state:<session_id>/<message_uid>"`, where the
session is the run's `owner_admitted.session_id` and `owner_admitted.db` locates the store. Message content
is never rewritten: compaction only flips `active`/`compacted`, and `api_content` is a separate column.
`_clone_message_rows` copies `message_uid` byte-exact, so a ref stays valid after a clone. `artifact`
outputs are `attachment:<task_attachments.id>#sha256=<hex>`, a blob already stored under
`attachments_root`. kanban.db never stores outputs inline.

**1b. Not the workflow `step_key`.** `task_runs.step_key` and `tasks.current_step_key` are workflow-stage
keys, copied into the run at claim (`_claim_and_open_run`). This feature never reads or writes them, except
for one rule: a run is only resumable while the stage has not changed (`source.step_key IS
tasks.current_step_key`). `run_steps.step_key` is a step inside one run. The two never share values.

## 2. Step boundaries and write points

Everything lives in a new module, `hermes_cli/kanban_run_steps.py`. `StepRecorder.from_env()` returns None
(no-op) unless `HERMES_KANBAN_CHECKPOINT=1` and the DB, run, and claim pins are present.
`bind_worker_context` sets `HERMES_KANBAN_CHECKPOINT=1` when the run row has `checkpointing=1`, which
`build_kanban_policy` copies into `kanban_json`. Steps are recorded only for the top-level agent
(`_delegate_depth == 0`). A `delegate_task` call counts as one unsafe `tool_call`, and delegated children
already cannot write the board (`_assert_not_delegated_child_mutation`). Each write is its own
`connect_closing` + `write_txn`, so a parallel segment's threads never share a connection. Each write also
re-checks `tasks.current_run_id = run_id AND claim_lock = ?`. If the lease is lost, `begin` raises
`StepLeaseLost`, and no side effect starts without a live claim.

| kind | `started` (before the effect) | `completed` (after the output is durable) | `input_hash` |
|---|---|---|---|
| `tool_call` | `agent/tool_executor.py:_dispatch_authorized_once`, after the hosted, plugin, pruned-arg and guardrail blocks pass and immediately before `_run_with_activity_heartbeat(... execute ...)`. This is the single real dispatch point for the sequential, concurrent and segmented paths. Blocked calls write no row because they have no effect. | `_commit_tool_result`, after `_flush_session_db_after_tool_progress` returns True and only when not `blocked`. `output_ref` is the uid of `tool_message` (`agent/message_metadata.py:message_uid_or_none`). | sha256 of canonical JSON `{name, args}`. The args are the **model-emitted** string as persisted on the assistant row, through `conversation_loop._canonicalize_tool_call_arguments`, not the args after plugin hooks rewrite them. |
| `llm_turn` | `agent/turn_api_call.py:perform_api_call`, before `agent._interruptible_api_call`. Idempotent on `llm:<api_call_count>`, so provider retries reuse the row. | `run_tool_round`, after the assistant tool-call row's `_flush_messages_to_session_db` succeeds; `turn_final_response.py:finish_text_response`, after its flush succeeds. `output_ref` is that assistant row's uid. | sha256 of `[session_id, message_uid of the last transcript row the request was built from]` |
| `artifact` | `kanban_db.py:add_attachment` when called under a live bound run: one row, written `completed` in the same txn as the attachment insert | same | sha256 of the blob |

Ordering contract: board `started` → side effect → state.db flush → board `completed`. Each `completed` is
committed before control returns to the loop. A sequential step is therefore durable before the next step
starts, and a parallel segment is durable before the next LLM turn. If `begin` fails (busy past
`write_txn` retries, or the lease is lost), the tool does not run, and the turn ends the same way
`session_persistence_failed` does.

**A step left `started`** (crash between the two writes) is resolved only at resume (§3), never by the
dying worker:
- `llm_turn`: no external effect. It is ignored, and the model call happens again.
- `tool_call`, and a tool row with that `tool_call_id` exists in the source lineage: the crash came after
  the flush. The step is reconciled as completed, with `output_ref` set to that row. `input_hash` must
  still match.
- `tool_call`, no row, `safe`: closed with a synthetic result, and the model may re-issue the call.
- `tool_call`, no row, `unsafe`: **escalate**.

**Replay class.** `kanban_run_steps.replay_class_for(tool_name)` returns `llm_turn` → `safe` (its recorded
output is served, and re-running an unrecorded LLM call has no external effect) and `artifact` → `safe`
(an immutable stored copy). For a tool it reads the Gap 1 policy file **only if present**, shape
`{tools: {<name>: safe|unsafe}, default: unsafe}`, path pending Gap 1. Lookup order: the file's `tools`
entry, then the tool registry's `replay` field, then the file's `default`, then `unsafe`. Any missing,
unknown or unparsable value is `unsafe`. **Until Gap 1 ships, every tool is `unsafe`.**
`agent/tool_result_classification.py:tool_may_have_side_effect` is a separate heuristic and is not used.

## 3. Supervised resume

**Eligibility.** Computed in `_claim_and_open_run` inside the claim txn. It covers both lanes, because
`claim_task` and `claim_review_task` share that function. The flag must be on, and the source must be the
task's latest run, and all of the following must hold:
- `checkpointing=1`
- `outcome IN ('crashed','timed_out','reclaimed')`
- `tasks.consecutive_failures > 0`
- `source.profile = tasks.assignee`
- `source.step_key IS tasks.current_step_key`
- the source has at least one `run_steps` row

If all hold, the new run row gets `resume_of_run_id = source.id` and the `claimed` event gets
`resume_of: source.id`. If any fails, the claim is a fresh run, identical to today. `unblock_task` and
`assign_task` both reset `consecutive_failures` to 0, so an operator unblock or a reassign always starts
fresh.

**Run identity: always a new `run_id`.** Reusing the old run is impossible for several reasons. Session
identity, the saved receipt, and the `owner_admitted` marker are all keyed by `(board, task, run_id)`
(`session_kanban.run_task`). `_end_run` has already closed the old row. Each claim mints its own
`claim_lock`. The chain is followed through `resume_of_run_id`, one hop: run C resumes B, and B's transcript
already contains A's rows.

**Flow.** The child holds `HERMES_KANBAN_TASK`, `RUN_ID`, `BOARD` and `CLAIM_LOCK` for the **new** run,
because `_default_spawn` and `bind_worker_context` are unchanged.
1. `build_kanban_policy` reads `task_runs.resume_of_run_id` and `checkpointing` into `kanban_json`.
2. `run_task`, when `resume_of_run_id` is set and before `admit_claim`, computes
   `kanban_run_steps.resume_plan(board_conn, authority.db, source_run_id)`:
   - Locate the source transcript: the source run's `owner_admitted {db, session_id}`. If that `db` is not
     this owner's store, escalate with `resume_source_unavailable`.
   - Walk the source steps in `seq` order against the source lineage rows (`SessionDB._resume_lineage_ids`,
     inactive rows included). Each **completed** step needs its `output_ref` row present, and for
     `tool_call` steps, `input_hash` must equal the hash recomputed from the assistant row that carries
     that `tool_call_id`. **Any mismatch is a divergence, and divergence escalates** with
     `resume_diverged: run M step S <tool>`. There is no partial salvage, and unproven history fails
     closed.
   - Apply the `started` rules from §2.
3. **Escalate**:
   `kb.block_task(conn, task_id, kind='needs_input', reason='resume_escalated: <cause>', expected_run_id=new_run)`
   plus a `resume_escalated {source_run_id, seq, tool_name, cause}` event, then raise
   `RuntimeStoreError('kanban_resume_escalated')`. `needs_input` is sticky, so `recompute_ready` will not
   re-promote it. The crash sweep ignores the card because it is no longer `running`. An operator unblock
   resets the counter, so the next claim is a fresh run.
4. **Seed** the new session in one `authority.db` write (`tracked_write`, like `admit_claim`):
   - clone the source lineage head's **active** rows into the new session with `db._clone_message_rows`
     (the same primitive `hermes_state_mutation_branch.branch_in_transaction` uses);
   - append one synthetic result per tool call in the tail assistant row that has no result. A call with
     no step row never ran, and a `safe` call left `started` did not finish. Each gets
     `make_tool_result_message(..., effect_disposition='none')` with the text "[Resume: this call did not
     complete before the worker stopped and has no recorded effect. Re-issue it if still needed.]";
   - write `state_meta['kanban_resume_seed:<new_sid>'] = {source_run_id, source_session_id, steps}`.

   The seed runs only if that marker is absent, so it is idempotent: a retry that takes the `saved` branch
   of `run_task` seeds a session that is still empty. The synthetic rows come before
   `replay_cleanup.strip_dangling_tool_call_tail`, so its heuristic never decides an effect here.
5. `admit_claim`, `connection.resume`, and submit run as today. The resumed child receives the prior
   transcript as ordinary session `history`. `_run_task_turns` prepends a resume note naming the source
   run, the last completed `seq`, and the closed calls.

**What "served from output_ref" means.** Completed steps, safe or unsafe, appear in the seeded transcript
as their recorded rows, so the loop never dispatches them again. An unsafe step is never re-executed: it is
either recorded, so it is served, or unrecorded, so the run escalates. Execution continues at the first
incomplete step: the model's next turn sees every finished result plus a "not completed" result for each
call that did not finish. Out of scope: the model choosing to issue an identical call again is a new step,
not a replay.

## 4. `kanban_resume_guard.py`

Change `_dispatcher_owned_run()` to `_dispatcher_owned_run(db, session_id, claim=None)`. The claim defaults
to the env pins (`HERMES_KANBAN_TASK`, `RUN_ID`, `CLAIM_LOCK`, `BOARD`, `DB`), read through
`gateway.session_context.get_session_env`. The guard exempts the session only when **all** of these hold:
1. every pin is present (`BOARD` must be present; `DB` is the authority);
2. `agent.kanban_turn_recovery.worker_claim_is_live(task_id, db_path, run_id, claim_lock, verify_pid=False)`
   is true: the task is `running`, `current_run_id` equals the run, the lock matches on the task and the run,
   and the lease has not expired;
3. `db.get_conversation_root(session_id)` is the `owner_admitted.session_id` of that run or of its
   `resume_of_run_id`.

Any missing pin, mismatch, or read error refuses: the check fails closed. The existing fail-open applies
only when a store cannot classify a session at all, and that stays unchanged. With the flag off, the
legacy check (`HERMES_KANBAN_TASK` is set) stays exactly as it is.

## 5. Circuit breaker

A resume is an ordinary claim, so its crash, timeout or stale claim goes through `_record_task_failure`
like any other. Step progress **never** resets `consecutive_failures`. Only `complete_task`, `unblock_task`,
`assign_task` and the parent-reopen reset clear it, and the dispatcher deliberately leaves it unchanged at
spawn (`_dispatch_lane_task`). With `DEFAULT_FAILURE_LIMIT = 2`, the sequence is: crash → `ready`
(failures=1) → resume → crash → failures=2 → `blocked` with `gave_up`. A per-task `max_retries` allows more
resumes. A resumed timeout gets a fresh `max_runtime_seconds` window (`enforce_max_runtime` uses
`r.started_at`), and the breaker is the bound on that.

## 6. Migration and flag

- `SCHEMA_SQL`: `CREATE TABLE IF NOT EXISTS run_steps` and its index. This is a new table, so the
  `executescript` in `connect()` creates it on both fresh and legacy boards.
- `kanban_db_connect.py`: append `("checkpointing", "checkpointing INTEGER NOT NULL DEFAULT 0")` and
  `("resume_of_run_id", "resume_of_run_id INTEGER")` to `_TASK_RUN_COLUMNS`. This is additive and
  idempotent through `_add_column_if_missing` in `_migrate_add_optional_columns`. Add both columns, in the
  same order, to the `task_runs` CREATE in `SCHEMA_SQL` and to `_REBUILD_SPECS['task_runs']`
  (`test_rebuilt_schema_matches_fresh` checks this). Add `run_steps` to
  `kanban_db.py:_delete_task_relations`.
- Flag: `kanban.durable_steps`, read like `review_dispatch_enabled` and default false. **With the flag off,
  behaviour is identical to today**: `checkpointing` stays 0, so the recorder is a no-op and
  `resume_of_run_id` is never set. The empty table and NULL/0 columns are inert. The guard keeps its legacy
  branch.

## 7. Test plan

| test | asserts |
|---|---|
| `test_steps_written_in_order` | with a fake provider, 3 tool calls produce ordered `started`→`completed` rows, each committed before the next `begin`, with `output_ref` pointing at real `state.db` uids |
| `test_begin_refuses_without_live_claim` | after the run is reclaimed, `begin` raises `StepLeaseLost` and the tool body never runs |
| `test_crash_after_n_steps_resumes` | kill after step N (all completed). The reclaimed run's resume has `resume_of_run_id` set and its session contains N results. A counting stub tool shows **0 re-executions**, the card finishes `done`, and the counter resets |
| `test_unsafe_started_escalates` | crash inside an unsafe tool, so the card goes `blocked`/`needs_input` with `resume_escalated`, and the tool count stays 1 |
| `test_started_with_flushed_row_reconciles` | crash between the state.db flush and `completed`: the step is treated as completed, with no escalation and no re-run |
| `test_safe_started_gets_synthetic_result` | with a policy file marking the tool `safe`, the seed adds an `effect_disposition='none'` row and the run continues |
| `test_divergence_escalates` | a tampered `input_hash` or a missing `output_ref` row leads to `resume_diverged` and a block |
| `test_resume_seed_idempotent` | crash between session creation and seeding: the retry seeds exactly once |
| `test_breaker_trips_on_resume_loop` | crash, resume, crash produces `gave_up` at `DEFAULT_FAILURE_LIMIT`, and `max_retries=3` allows two resumes |
| `test_unblock_starts_fresh` | after an escalation and an operator unblock, the next run has `resume_of_run_id IS NULL` |
| guard: `test_refuses_unsupervised_resume` | a kanban session is refused with no pins, with only `HERMES_KANBAN_TASK` (flag on), with a stale or mismatched lock, with an expired lease, or with another run's session |
| guard: `test_allows_live_matching_claim` | live claim plus the run's own or resume-source session: allowed |
| `test_flag_off_unchanged` | flag off: no `run_steps` rows, `checkpointing=0`, a crash retry gets an empty session, and the existing `test_guard_exempts_dispatcher_owned_run` passes unchanged |
| migration | a legacy board gains the table and columns, a second `init_db` is a no-op, and the rebuilt schema matches a fresh one |

## 8. Open questions

1. **Cloud Beau**: confirm the policy file path, and the precedence between the file and the tool's `replay`
   field. §2 assumes the file wins.
2. **Human**: should the guard tightening (§4) ship unconditionally, as a security fix, instead of behind
   the flag? The card's "flag off = identical" rule keeps it behind the flag here.
3. **Human**: an operator unblock after an escalation currently means "start fresh", not "treat the step as
   done". Is that acceptable for v1? Separately, rate-limited exits do not increment the counter, so they
   never resume.
