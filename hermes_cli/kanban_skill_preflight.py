"""Resolve pinned skills as the assignee, before admitting deterministic startup failures.

Creation rejects invalid pins (ValueError); dispatch rechecks legacy cards and skills
removed/disabled since creation. No pins is a strict no-op. Resolver checks skip skill
activation: no credential prompts, dependency installs, shell preprocessing or usage bumps.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def pinned_skill_error(assignee: str | None, skills: Iterable[str] | None,
                       workspace: str | None = None) -> str | None:
    identifiers = list(dict.fromkeys(skills or ()))
    if not identifiers:
        return None
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from agent.skill_commands import ambiguous_skill_label
    from agent.skill_utils import get_disabled_skill_names, normalize_skill_lookup_name
    from hermes_cli.kanban_db_dispatch import _worker_profile_scope
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
    from tools.skills_tool import skill_view

    profile = normalize_profile_name(assignee) if assignee else None
    if not profile:
        return f"Pinned skills require an assignee profile: {', '.join(identifiers)}"
    try:
        home = resolve_profile_env(profile)
    except (FileNotFoundError, ValueError):
        return f"Pinned skills unavailable for assignee {profile}: {', '.join(identifiers)} (profile unavailable)"
    # Never borrow the creator/dispatcher's trusted project cwd. The actual worker
    # resolves from its task workspace; a not-yet-created scratch has no project.
    cwd = workspace if workspace and Path(workspace).is_dir() else home
    with _worker_profile_scope(home):
        token = set_session_cwd(cwd)
        try:
            disabled = get_disabled_skill_names(platform="cli")
            missing = []
            for identifier in identifiers:
                payload = json.loads(skill_view(normalize_skill_lookup_name(identifier),
                                                preprocess=False, resolve_only=True, platform="cli"))
                name = payload.get("name", identifier)
                if (not payload.get("success") or name in disabled or identifier in disabled
                        or (":" in name and name.split(":", 1)[1] in disabled)):
                    label = ambiguous_skill_label(identifier, payload) or identifier
                    detail = payload.get("error")
                    missing.append(f"{label} ({detail})" if detail else label)
        finally:
            reset_session_cwd(token)
    if missing:
        return f"Pinned skills unavailable for assignee {profile}: {', '.join(missing)}"
    return None
