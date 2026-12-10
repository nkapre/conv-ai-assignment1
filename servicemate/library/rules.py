"""Versioned business rules — V20 special challenge "Changing rules" (owner: Dev A, lead).

The rule engine is code, not prompt text:
  * rule(name, on)          -> value valid on a date (effective_from inclusive)
  * fine_between(a, b)      -> per-day fine accrual across a rule change
  * policy_text(topic, on)  -> the answer the agent must ground on, including
                               "this changed on <date>" / "this will change on"

Design decision forced by the challenge (Task 6): forward-looking decisions
(renewal limit, hold days, cancellation fee, block limit, loan period) use the
rule valid on the *session date*. Fines are priced *per overdue day at the rate
valid on that day*, so a member is never charged the new rate retroactively for
days that were overdue under the old rule. Holds keep the expiry computed when
they were created (grandfathered).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

SEED = Path(__file__).resolve().parents[2] / "data" / "seed" / "rules.json"


@dataclass(frozen=True)
class RuleValue:
    name: str
    value: float
    effective_from: date
    version: int          # 1-based index of the version in force
    label: str
    unit: str


def _d(s: str | date) -> date:
    return s if isinstance(s, date) else date.fromisoformat(s)


@lru_cache(maxsize=4)
def _load(path: str = str(SEED)) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rules = {}
    for r in data["rules"]:
        versions = sorted(r["versions"], key=lambda v: v["effective_from"])
        rules[r["name"]] = {**r, "versions": versions}
    return {"rules": rules, "topics": data["topics"]}


def rule(name: str, on: str | date) -> RuleValue:
    on = _d(on)
    spec = _load()["rules"][name]
    chosen, idx = None, 0
    for i, v in enumerate(spec["versions"], start=1):
        if _d(v["effective_from"]) <= on:
            chosen, idx = v, i
    if chosen is None:
        raise ValueError(f"no version of {name} valid on {on}")
    return RuleValue(name, chosen["value"], _d(chosen["effective_from"]), idx,
                     spec["label"], spec["unit"])


def value(name: str, on: str | date):
    return rule(name, on).value


def change_near(name: str, on: str | date, window_days: int = 31):
    """Return (kind, version_dict) if the rule changed recently or will change soon."""
    on = _d(on)
    for v in _load()["rules"][name]["versions"][1:]:
        eff = _d(v["effective_from"])
        if on - timedelta(days=window_days) <= eff <= on:
            return "changed", v
        if on < eff <= on + timedelta(days=window_days):
            return "upcoming", v
    return None


def fine_between(first_overdue_day: date, last_day: date) -> tuple[float, list[dict]]:
    """Fine for each day in [first_overdue_day, last_day] at that day's rate."""
    total, segments, day = 0.0, [], first_overdue_day
    while day <= last_day:
        rate = value("late_fine_per_day", day)
        if segments and segments[-1]["rate"] == rate:
            segments[-1]["days"] += 1
            segments[-1]["to"] = day.isoformat()
        else:
            segments.append({"from": day.isoformat(), "to": day.isoformat(), "days": 1,
                             "rate": rate})
        total += rate
        day += timedelta(days=1)
    return total, segments


def topics() -> list[str]:
    return sorted(_load()["topics"])


def policy_text(topic: str, on: str | date) -> dict:
    on = _d(on)
    names = _load()["topics"].get(topic)
    if not names:
        return {"ok": False, "error_code": "UNKNOWN_TOPIC",
                "message": f"No policy topic {topic!r}. Known topics: {', '.join(topics())}."}
    lines, versions = [], {}
    for n in names:
        rv = rule(n, on)
        versions[n] = rv.version
        line = f"{rv.label}: {rv.value:g} {rv.unit} (in force since {rv.effective_from})"
        near = change_near(n, on)
        if near and near[0] == "changed":
            prev = [v for v in _load()["rules"][n]["versions"] if _d(v["effective_from"]) < _d(near[1]["effective_from"])][-1]
            line += f"; changed on {near[1]['effective_from']} from {prev['value']:g}"
        elif near and near[0] == "upcoming":
            line += f"; will change to {near[1]['value']:g} on {near[1]['effective_from']}"
        lines.append(line)
    return {"ok": True, "topic": topic, "as_of": on.isoformat(), "rules": lines,
            "rule_versions": versions}


def rules_block(on: str | date) -> str:
    """Compact rules-in-force block injected into prompts by code."""
    on = _d(on)
    out = [f"Rules in force on {on.isoformat()} (use ONLY these):"]
    for n in _load()["rules"]:
        rv = rule(n, on)
        out.append(f"- {n} = {rv.value:g} {rv.unit}")
    return "\n".join(out)
