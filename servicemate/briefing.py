"""Own improvement (Task 6b): proactive session-start briefing (owner: Dev C).

Problem seen in early test runs: returning members asked about a renewal or
a fine without knowing that a rule had changed since their last visit, or
that a hold was about to expire. The briefing is computed by code (no LLM)
at the first turn of each session from three sources:
  * rule versions whose effective_from is in (last_seen, today]
  * open loans that are overdue or due within 3 days
  * ready reservations and their hold expiry
It costs zero LLM tokens and is measured in eval_quality.py (fraction of
returning-session cases where the member is told about a relevant change).
"""
from __future__ import annotations

from datetime import date, timedelta

from .library import rules as R


def rule_changes_between(last_seen: str | None, today: str) -> list[str]:
    if not last_seen:
        return []
    a, b = date.fromisoformat(last_seen), date.fromisoformat(today)
    out = []
    for name, spec in R._load()["rules"].items():
        vs = spec["versions"]
        for prev, v in zip(vs, vs[1:]):
            eff = date.fromisoformat(v["effective_from"])
            if a < eff <= b:
                out.append(f"{spec['label']} changed on {eff} from {prev['value']:g} to {v['value']:g} {spec['unit']}")
    return out


def build(registry, last_seen: str | None, today: str) -> str:
    lines = []
    changes = rule_changes_between(last_seen, today)
    if changes:
        lines.append("Since your last visit, these library rules changed: " + "; ".join(changes) + ".")
    t = date.fromisoformat(today)
    loans = registry.call("get_my_loans", {})
    for ln in loans.get("loans", []) if loans.get("ok") else []:
        due = date.fromisoformat(ln["due_date"])
        if due < t:
            lines.append(f"'{ln['title']}' was due on {ln['due_date']} and is overdue.")
        elif due <= t + timedelta(days=3):
            lines.append(f"'{ln['title']}' is due on {ln['due_date']}.")
    res = registry.call("get_my_reservations", {})
    for r in res.get("reservations", []) if res.get("ok") else []:
        if r["status"] == "ready":
            lines.append(f"'{r['title']}' is ready for pickup at {r['pickup_branch']} until {r['hold_until']}.")
    return " ".join(lines)
