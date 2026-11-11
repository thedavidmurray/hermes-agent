# Primary response deadline: synchronous cancellation feasibility gate

Task: `t_4da722fe`. Date: 2026-11-11. Status: **LIMITATION REPRODUCED; FEATURE NOT IMPLEMENTED OR ACTIVATED.**

## Outcome

The requested hard primary elapsed bound cannot be established by adding a shared timer to the existing synchronous socket-abort machinery. A real SDK request blocked before socket ownership survives both its 100ms timeout and Hermes cancellation. It can subsequently send the original primary request after cancellation. Starting fallback at that cutoff would therefore violate the no-abandoned-worker/no-concurrent-primary requirement. Waiting for the owner preserves ordering but supplies no demonstrated elapsed upper bound.

This is a tested limitation of the examined transport/cancellation path, **not a proof that a different transport or process architecture is impossible**. No unsupported deadline option, retry wrapper, route change, production installation, or feature stub was added. The task remains incomplete pending a cancellation boundary that can prove owner termination before fallback. Existing downstream verifier `t_a51ba5a7` remains responsible for final integrated-runtime acceptance.

## Source identity and isolation

- Installed repository: `/Users/djm/.hermes/hermes-agent`, existing dirty edits preserved.
- Isolated worktree: `/Users/djm/.herdr/worktrees/hermes-agent/t_4da722fe`.
- Branch: `kilo/t_4da722fe-primary-deadline`.
- Base: `2bd378ed1b8d6bf2192cb26e0a55ff3091e6bd19`.
- Python 3.11.13; OpenAI 2.24.0; httpx 0.28.1.
- `source-snapshot.json` records matching installed/worktree hashes for six runtime files and the installed checkout's unrelated dirty-path inventory at observation time. It is not a whole-system immutability claim under concurrent agents.
- The only new executable code is a characterization test. No runtime file, profile configuration, service, scheduled job, or vendor route was changed.

## Reproducer and observed facts

All SDK traffic goes to a loopback `ThreadingHTTPServer`. `trust_env=False` prevents environmental HTTP proxies; SDK `max_retries=0`. A controlled `socket.getaddrinfo` gate maps the reserved test hostname to loopback only after explicit release; there is no external DNS or vendor inference. Each fixture releases and joins its request owner and server, including assertion-failure cleanup. Thread shutdown/SDK close is recorded on the request owner.

| Case | Discriminating oracle | Result |
| --- | --- | --- |
| Nonstream and SSE-opening, interrupt and stale abort (4 cases) | Real `ClientLifecycleMixin` abort; hold DNS >2s after 100ms timeout; inspect wire count, poison flag, owner liveness | Zero shutdown-able sockets; cache poisoned; owner still alive; zero wire requests before release; exactly one original request after release |
| Actual inline `direct_api_call` entrypoint | Real request dispatcher, stale watchdog, request registry, SDK/httpx; shorten stale timeout to 100ms | Actual watchdog fires; zero sockets; owner remains alive >2s; after release one late primary request succeeds; watchdog/heartbeat and abort registration are cleaned up |
| Established HTTP headers read | Shutdown actual SDK socket; join owner; server observes EOF | One socket shutdown; one wire request; `APIConnectionError`; owner closes client and terminates |
| Established SSE read with partial text | Deliver `a`, block next frame, shutdown SDK socket; join owner; observe peer EOF | One socket shutdown; one wire request; partial `a`; raw SDK iteration reaches EOF without an exception; owner terminates |
| Existing stream monitor abandonment | Execute real `_note_attempt_kill` bookkeeping with deliberately blocked worker | After third kill, `_call_done` is set while worker remains alive; fixture explicitly releases/joins it afterward |

The four direct abort observations remained alive for 2.024–2.127 seconds after abort in the retained run, despite 0.1-second SDK timeouts. The inline entrypoint separately remains alive for its two-second observation. These are **lower-bound observations**, not measurements of an upper bound. Held DNS is deterministic injection into the real sync transport, not a claim about incident-time DNS behavior.

The SSE-opening DNS cases intentionally return finite JSON once released; they test opening/DNS ownership, not stream chunk semantics. The separate established-SSE case uses real SSE framing and partial delivery. The monitor case is bookkeeping-level, not a full conversation/fallback integration test. No fallback is launched in these fixtures; `fallback_started=false` denotes that deliberate absence, not a tested fallback implementation.

The inline case replaces client construction/close with a synthetic loopback SDK and stubs presentation/activity callbacks, and selects a short stale timeout. It does not replace the dispatcher, SDK request, abort machinery, request registry, timer, HTTP transport, or resolver wait.

## Why the proposed shortcuts do not satisfy this card

- An SDK/httpx timeout is not demonstrated as a total wall-clock deadline around blocking resolver work.
- `force_close_tcp_sockets` can interrupt established socket reads but has no socket to interrupt in the controlled DNS window.
- Poisoning/removing a client cache entry prevents reuse; it does not terminate the current call.
- `_call_done`, monitor abandonment, daemon threads, or a caller-side timeout are not an owner-thread join receipt.
- An auxiliary stream consumer checking a host deadline at the next chunk does not close an indefinitely blocked pre-socket/next-frame operation; existing auxiliary work is not proof of this stronger contract.
- Transport closure may present as clean raw-SDK SSE EOF after partial text. Closure and delivery success/non-replay must remain separate state checks.

A future architecture must provide cancellation of the complete in-flight operation, bounded termination acknowledgment and post-cutoff dispatch exclusion before starting fallback. A joined, isolated process is one candidate to investigate, not an approved or implemented solution. Any admission-only/cooperative budget must be explicitly labeled weaker than the requested hard synchronous bound rather than silently substituted.

## Tests and exact commands

From the isolated source root:

```sh
HERMES_PYTHON=/Users/djm/.hermes/hermes-agent/.venv/bin/python \
HERMES_TEST_FILE_RETRIES=0 scripts/run_tests.sh \
  tests/agent/test_primary_deadline_cancellation_limits.py --tb=short \
  --junitxml=/Users/djm/.hermes/kanban/boards/edgeless/workspaces/t_4da722fe/evidence/cancellation.xml \
  -o junit_logging=all -o junit_log_passing_tests=true
```

Observed: **8 passed, 0 failed**, 14.5s runner wall. `cancellation-characterization.txt`, `cancellation.xml`, and `case-observations.json` retain output and per-case observations. Green means limitations were reproduced, not that a deadline feature works. This suite also passed an earlier eight-case run before the final type-clarity edit.

`existing-regressions.txt` preserves the exact additional command selecting 13 existing files for direct inline contexts, stale timeout/abandonment, socket interrupts, timeout→429 fallback, stream retry/backoff/route changes, partial finish/continuation, stale breaker resets, maximum stream lifetime and single-writer protection. Observed: **70 passed, 0 failed, 1 skipped**, 58.5s runner wall. The skip is existing `pytest.importorskip("anthropic")` in `test_transient_drops_retry_with_capped_exponential_backoff`; optional Anthropic SDK is absent in this Python environment. No package installation or vendor request was used to conceal that gap.

An initial positive-control assertion incorrectly required socket shutdown to raise an exception for raw SSE. Retained `first-characterization-failure.txt.gz` shows **4 passed, 1 failed** and partial text `a` with client closed and owner stopped. The final oracle requires actual peer EOF and owner/client cleanup, and separately records the partial/exception result. It does not claim raw EOF proves a complete answer.

## Verification not established

No integrated `primary_response_budget_seconds` implementation exists. Consequently the requested shared budget across empty/thinking/reconnect/rebuild/tool cycles, deadline-aware 429/backoff, healthy/tool-only parity, fallback-failure/cooldown behavior, and feature-versus-unchanged-baseline wire-count non-amplification remain **UNVERIFIED**. Existing-regression passes are not replacements for those integrated checks. The broader repository suite was not run. Independent review is pending.

A 120-second value remains illustrative only; no healthy-primary threshold is selected. Production behavior, fallback latency, historical incident causation, and NVIDIA recovery are not newly verified by this report. No live inference probe is authorized or performed.

## Resume requirements

1. Independently rerun the cancellation reproducer and review this exact test-only diff.
2. Design and offline-prove a cancellation boundary covering pre-socket DNS/connect, established read, SSE, interruption and partial-output ownership without abandoned workers or overlapping fallback.
3. Only then implement the disabled-by-default monotonic logical primary-response budget with existing stricter guards conjunctive and no added wire calls.
4. Run the complete requested integrated matrix and release `t_a51ba5a7` for independent verification. Installation/activation remains a separate, unauthorized-on-this-card scope.
