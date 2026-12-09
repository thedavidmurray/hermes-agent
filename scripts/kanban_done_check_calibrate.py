#!/usr/bin/env python3
"""Calibrate the shadow Jev done-claim judge against verifier verdicts.

Joins <board>/done_check/jev.jsonl (one row per completion, by card id) with the latest
verifier/critic/ombudsman verdict on that card, writes a labeled answers file, runs
``jev calibrate`` on it and writes a markdown report.

Positive class = the verifier REJECTED the card (what a Jev gate would block on).
Derived questions per row (criteria differ per card, so c1..cN don't line up across cards):
  worst     = min p(met) over the card's criteria  -> flag when LOW (gate on the worst item)
  all_met   = the "all criteria met" companion      -> flag when LOW
  evidence  = "evidence present" companion          -> flag when LOW

``--backfill N`` first runs the shadow judge (read-only on the board, one Jev request per card)
for up to N verifier-labeled completions that have no Jev row yet; those rows carry
``backfill: true`` because the judge saw the card after the fact.

The gate rule is the card's: gate only if precision >= target at the Wilson lower bound with
>= 100 labeled completions; otherwise the report says SHADOW ONLY.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kanban_done_check_replay import verifier_verdicts

JEV = os.path.expanduser("~/claude-projects/tools/jev/jev")
QUESTIONS = ("worst", "all_met", "evidence")
MIN_COMPLETIONS = 100


def _noul(ans):
    if isinstance(ans, dict):
        v = ans.get("noul", ans.get("score"))
        return float(v) if isinstance(v, (int, float)) else None
    return None


def derive(row: dict) -> dict | None:
    answers = row.get("answers") or {}
    crit = [_noul(v) for k, v in answers.items() if k.startswith("c") and k[1:].isdigit()]
    crit = [c for c in crit if c is not None]
    out = {}
    if crit:
        out["worst"] = {"noul": min(crit)}
    if _noul(answers.get("all_met")) is not None:
        out["all_met"] = {"noul": _noul(answers["all_met"])}
    if _noul(answers.get("evidence_present")) is not None:
        out["evidence"] = {"noul": _noul(answers["evidence_present"])}
    return out or None


def load_jev(path: Path) -> dict[str, dict]:
    """card id -> latest ok row."""
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("status") == "ok" and row.get("id"):
            latest[row["id"]] = row
    return latest


def run_calibrate(answers: Path, q: str, target: float, min_n: int) -> str:
    proc = subprocess.run(
        [sys.executable, JEV, "calibrate", str(answers), "--q", q, "--label", "rejected",
         "--target", str(target), "--min-n", str(min_n), "--flag-when", "low"],
        check=False, capture_output=True, text=True, timeout=120)
    return (proc.stdout + proc.stderr).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="edgeless")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--backfill", type=int, default=0)
    ap.add_argument("--report", help="markdown report path (default <board>/done_check/calibration-<date>.md)")
    a = ap.parse_args()

    board_dir = Path(os.path.expanduser(f"~/.hermes/kanban/boards/{a.board}"))
    conn = sqlite3.connect(f"file:{board_dir / 'kanban.db'}?mode=ro", uri=True)
    verdicts = verifier_verdicts(conn)
    total_done = conn.execute("SELECT count(DISTINCT task_id) FROM task_runs WHERE outcome='completed'").fetchone()[0]
    conn.close()
    log_dir = board_dir / "done_check"
    jev_log = log_dir / "jev.jsonl"
    rows = load_jev(jev_log)

    if a.backfill:
        from hermes_cli import kanban_done_check as dc
        todo = [t for t in sorted(verdicts) if t not in rows][: a.backfill]
        for i, tid in enumerate(todo, 1):
            r = dc.run_jev_shadow(tid, a.board, None)
            print(f"backfill {i}/{len(todo)} {tid} {r.get('status')} {r.get('error') or ''}", flush=True)
            # mark the row we just appended as retrospective
            lines = jev_log.read_text().splitlines()
            last = json.loads(lines[-1]); last["backfill"] = True
            lines[-1] = json.dumps(last, ensure_ascii=False)
            jev_log.write_text("\n".join(lines) + "\n")
        rows = load_jev(jev_log)

    labeled = []
    for tid, row in rows.items():
        v = verdicts.get(tid)
        d = derive(row)
        if v is None or d is None:
            continue
        labeled.append({"id": tid, "rejected": v == "reject", "backfill": bool(row.get("backfill")),
                        "answers": d})
    answers_path = log_dir / "jev-labeled.jsonl"
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    answers_path.write_text("".join(json.dumps(r) + "\n" for r in labeled))

    n = len(labeled)
    pos = sum(1 for r in labeled if r["rejected"])
    n_backfill = sum(1 for r in labeled if r["backfill"])
    outputs = {q: (run_calibrate(answers_path, q, a.target, a.min_n) if n else "no labeled rows")
               for q in QUESTIONS}
    gated = {q for q, o in outputs.items() if "GATE at" in o and "NO GATE" not in o}
    decision = ("GATE CANDIDATE: " + ", ".join(sorted(gated))) if (gated and n >= MIN_COMPLETIONS) else "SHADOW ONLY"
    why = (f"fewer than {MIN_COMPLETIONS} labeled completions" if n < MIN_COMPLETIONS
           else f"no question clears precision >= {a.target:.2f} at the Wilson lower bound" if not gated
           else "precision proven on this board's verifier labels")

    report = Path(a.report) if a.report else log_dir / f"calibration-{time.strftime('%Y-%m-%d')}.md"
    md = [f"# Jev done-claim judge: calibration ({a.board}, {time.strftime('%Y-%m-%d %H:%M %Z')})", "",
          f"- Completed cards on board: {total_done}",
          f"- Cards with a Jev answer logged: {len(rows)}",
          f"- Cards with a verifier verdict: {len(verdicts)}",
          f"- Labeled rows (Jev answer + verdict): {n} ({n_backfill} backfilled), "
          f"verifier rejections: {pos}",
          f"- Target: precision >= {a.target} at the 95% Wilson lower bound, positive class = verifier rejected,"
          " flag when p(met) is low.", "",
          f"## Decision: {decision}", "", f"Reason: {why}.", "",
          "Backfilled rows were judged after the fact on the final card state; they may be easier than"
          " live rows. Re-run once live rows alone reach the minimum before turning a gate on.", ""]
    for q in QUESTIONS:
        md += [f"## `{q}`", "", "```", outputs[q], "```", ""]
    report.write_text("\n".join(md))
    print(report)
    print(decision, "-", why)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
