#!/usr/bin/env python3
"""Replay the done-claim code gate over past completions (read-only) to measure false blocks.

Reads completed runs from a kanban DB (opened read-only), re-runs the code gate on each run's
metadata (tests NOT re-run unless --run-tests), joins the parent card's verifier verdict, and
prints counts plus every block. A block on a card a verifier approved is a false block.

  python3 scripts/kanban_done_check_replay.py [--db PATH] [--days 3] [--json-out FILE]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hermes_cli.kanban_done_check import run_code_check

APPROVE = ("approve", "approved", "pass", "passed", "verified", "accept", "accepted", "ship", "done")
REJECT = ("reject", "rejected", "fail", "failed", "changes", "request_changes", "block", "not_verified")


def verdict_label(md: dict) -> str | None:
    for key in ("verdict", "review_outcome", "decision", "disposition"):
        v = md.get(key)
        if isinstance(v, str) and v.strip():
            low = v.strip().lower()
            if low.startswith(REJECT) or "reject" in low or "changes" in low:
                return "reject"
            if low.startswith(APPROVE) or "approv" in low or "pass" in low:
                return "approve"
    return None


def verifier_verdicts(conn) -> dict[str, str]:
    """parent card id -> latest verifier-family verdict (approve|reject)."""
    out: dict[str, tuple[int, str]] = {}
    rows = conn.execute(
        "SELECT r.task_id, r.ended_at, r.metadata, r.profile FROM task_runs r "
        "WHERE r.outcome='completed' AND r.profile IN ('verifier','critic','ombudsman') "
        "AND r.metadata IS NOT NULL").fetchall()
    for task_id, ended, meta, _profile in rows:
        try:
            md = json.loads(meta)
        except ValueError:
            continue
        label = verdict_label(md) if isinstance(md, dict) else None
        if not label:
            continue
        targets = [p for (p,) in conn.execute(
            "SELECT parent_id FROM task_links WHERE child_id=?", (task_id,))] or [task_id]
        for t in targets:
            if t not in out or (ended or 0) > out[t][0]:
                out[t] = (ended or 0, label)
    # same-card review: verifier completed the reviewed card itself
    return {k: v for k, (_, v) in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path.home() / ".hermes/kanban/boards/edgeless/kanban.db"))
    ap.add_argument("--days", type=float, default=3)
    ap.add_argument("--run-tests", action="store_true")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    conn = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    since = int(time.time() - a.days * 86400)
    verdicts = verifier_verdicts(conn)
    rows = conn.execute(
        "SELECT r.task_id, r.id, r.profile, r.metadata, t.workspace_path FROM task_runs r "
        "JOIN tasks t ON t.id=r.task_id WHERE r.outcome='completed' AND r.ended_at>=? "
        "ORDER BY r.ended_at", (since,)).fetchall()
    counts, blocks, out = Counter(), [], []
    for tid, run_id, profile, meta, wpath in rows:
        try:
            md = json.loads(meta) if meta else {}
        except ValueError:
            md = {}
        res = run_code_check(md if isinstance(md, dict) else {}, workspace_path=wpath, cwd=None,
                             run_tests=a.run_tests)
        v = verdicts.get(tid)
        counts[res.verdict] += 1
        counts[f"{res.verdict}/{v}"] += 1
        rec = {"id": tid, "run": run_id, "profile": profile, "verdict": res.verdict,
               "verifier": v, "reasons": res.reasons, "warnings": res.warnings, "repo": res.repo}
        out.append(rec)
        if res.verdict == "block":
            blocks.append(rec)
    print(f"completions={len(rows)} since={time.strftime('%Y-%m-%d %H:%M', time.localtime(since))}")
    print(json.dumps(dict(sorted(counts.items())), indent=1))
    print(f"FALSE BLOCKS (blocked, verifier approved): "
          f"{sum(1 for b in blocks if b['verifier'] == 'approve')}")
    for b in blocks:
        print(f"- {b['id']} [{b['profile']}] verifier={b['verifier']}: {'; '.join(b['reasons'])[:300]}")
    if a.json_out:
        Path(a.json_out).write_text("\n".join(json.dumps(r) for r in out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
