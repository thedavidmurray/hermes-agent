"""Infrastructure retry policy shared by live dispatch and read-only historical replay.

No schema or daemon-local state: the closed run owns its retry deadline. Unknown
errors remain task failures; free-form worker output cannot exempt a task error.
"""
from __future__ import annotations

import ast
import json
import re
import time

BACKOFF_SECONDS = (60, 300, 900, 3600)
OUTPUT_SEP = " Worker's last output: "


# Only complete, known transport diagnostics qualify. In particular, a prefix or
# traceback fragment in task output is not authoritative transport evidence.
_OWNER_REASON = r"(?:draining|gateway_draining|receipt timeout|Gateway (?:draining|starting): [a-z_]+)"
_OWNER_SILENT = rf"Kanban owner silent for [0-9]+s(?:: {_OWNER_REASON})?"
_OWNER_DIAGNOSTIC = re.compile(
    r"(?:Session: local-[0-9a-f]{64} )?"
    r"(?:hermes: a source update is unfinished; run `hermes update` from a shell to finish it )?"
    rf"(?:{_OWNER_SILENT}|Kanban owner refused: (?:{_OWNER_REASON}|{_OWNER_SILENT}))"
)


def _is_owner_diagnostic(text: str) -> bool:
    # strip only outer line terminators, never collapse multiline task output.
    return _OWNER_DIAGNOSTIC.fullmatch(text.rstrip("\r\n")) is not None


def infra_bucket(error: str | None, metadata: dict | None = None) -> str | None:
    """Live authority comes ONLY from a dispatcher-owned structured stamp.

    Never infer an exemption from exception messages, logs, or worker output.
    Callers mint the stamp at a typed failure or validated native event.
    """
    meta = metadata or {}
    if meta.get("infrastructure") is True:
        return meta.get("infra_bucket") or "host_spawn"
    return None


def infer_historical_infra_bucket(error: str | None, metadata: dict | None = None) -> str | None:
    """Lossy retrospective inference, NEVER authority for live retry exemptions.

    Legacy rows lack typed evidence. Replay buckets are estimates, not proof
    that those failures could safely receive a live exemption today.
    """
    typed = infra_bucket(error, metadata)
    if typed:
        return typed
    head, sep, output = (error or "").partition(OUTPUT_SEP)
    if re.search(r"managed worker lost:|after its managed worker was lost", head, re.IGNORECASE):
        return "worker_lost"
    if _is_owner_diagnostic(head):
        return "owner_unavailable"
    if re.match(r"worker exited (?:cleanly \(rc=0\)|rc=0) without kanban_complete\b", head, re.IGNORECASE):
        return "missing_lifecycle"
    # The bootstrap refuses BEFORE an agent starts. Recognize its exact stderr
    # prefix, not a phrase quoted inside the worker's model response.
    dep = "hermes: no dependency environment is committed for this install"
    if head.startswith(dep):
        return "dependency_environment"
    if sep and re.fullmatch(r"pid \d+ (?:not alive|exited with code \d+)", head):
        try:
            stderr = ast.literal_eval(output)
        except (SyntaxError, ValueError):
            return None
        if not isinstance(stderr, str):
            return None
        diagnostic = dep + "; run `hermes pm repair`"
        parts = stderr.split(diagnostic)
        prefix = parts[0].strip()
        # The log appends across attempts and keeps only the last 400 chars;
        # permit a truncated first repetition, not arbitrary quoted prose.
        session_prefix = re.fullmatch(
            r"(?:Session: )?local-[0-9a-f]{64} Kanban owner refused: Kanban execution unknown; retained by owner",
            prefix,
        )
        if (len(parts) > 1 and all(not part.strip() for part in parts[1:])
                and (not prefix or diagnostic.endswith(prefix) or session_prefix)):
            return "dependency_environment"
        if _is_owner_diagnostic(stderr):
            return "owner_unavailable"
    return None


def spawn_failure_bucket(exc: Exception) -> str | None:
    """Classify concrete transport and host exceptions before a worker starts."""
    from gateway.systemd_scope import RestartSafeScopeUnavailable
    from hermes_cli.gateway_client import GatewayUnavailableError
    from hermes_cli.kanban_worker_preflight import ProfileConfigUnavailable
    from pm.environments import NoCommittedEnvironment

    if isinstance(exc, NoCommittedEnvironment):
        return "dependency_environment"
    if isinstance(exc, GatewayUnavailableError):
        return "owner_unavailable"
    if isinstance(exc, (RestartSafeScopeUnavailable, ProfileConfigUnavailable)):
        return "host_spawn"
    return None


def retry_metadata(conn, task_id: str, bucket: str, *, now: int | None = None) -> dict:
    """Capped infra streak (reset by any other outcome) and restart-stable deadline.

    Call before ending the current run, under the board write transaction. Four
    rows suffice: at/above the fourth consecutive infra death the delay is hourly.
    """
    attempt = 1
    rows = conn.execute(
        "SELECT error, metadata FROM task_runs WHERE task_id=? AND ended_at IS NOT NULL "
        "ORDER BY id DESC LIMIT 3", (task_id,),
    )
    for row in rows:
        try:
            meta = json.loads(row["metadata"] or "{}")
        except (ValueError, TypeError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        if not infra_bucket(row["error"], meta):
            break
        attempt += 1
    delay = BACKOFF_SECONDS[attempt - 1]
    return {"infrastructure": True, "infra_bucket": bucket, "infra_attempt": attempt,
            "retry_delay_seconds": delay, "retry_at": (int(time.time()) if now is None else now) + delay}


def budget_fallback(conn, task_id: str, budget_max: int | None) -> str | None:
    """One small-budget escalation, only to an installed, larger-budget lane.

    Defaults to the swarm's coordinator, hive; installations can set
    kanban.budget_fallback_profile. Missing/disabled targets fail closed to the
    normal task-failure path. Existing model/provider pins are left untouched.
    """
    if not isinstance(budget_max, int) or isinstance(budget_max, bool) or not 0 < budget_max <= 15:
        return None
    if conn.execute("SELECT 1 FROM task_events WHERE task_id=? AND kind='budget_escalated' LIMIT 1",
                    (task_id,)).fetchone():
        return None
    from pathlib import Path
    import hermes_yaml as yaml
    from hermes_cli.profiles import resolve_profile_env
    from hermes_cli.config import load_config
    target = (load_config() or {}).get("kanban", {}).get("budget_fallback_profile", "hive")
    if not isinstance(target, str) or not target.strip():
        return None
    row = conn.execute("SELECT assignee FROM tasks WHERE id=?", (task_id,)).fetchone()
    if not row or row["assignee"] == target:
        return None
    try:
        home = resolve_profile_env(target)
        config = yaml.safe_load((Path(home) / "config.yaml").read_text(encoding="utf-8")) or {}
        if not isinstance(config, dict) or not isinstance(config.get("agent"), dict):
            return None
        turns = config["agent"].get("max_turns", 0)
    except (FileNotFoundError, OSError, TypeError, ValueError, yaml.YAMLError):
        return None
    return target if isinstance(turns, int) and turns > budget_max else None
