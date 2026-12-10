"""Checks on the model's structured output (owner: Dev B) — Task 2(c).

`check()` returns (clean_obj, errors, repairs):
  errors   hard problems -> trigger the recovery strategy in nlu.py
  repairs  safe automatic fixes (case of branch names, dropped unknown
           slots, recomputed `missing`) that are logged but not retried.

Format checks: JSON object, required keys, types, known intents/slots.
Business-rule checks (domain): id formats (B###, R####, L####), branch in
the branch list, policy topic known, memory keys whitelisted and values free
of contact details, at most 4 requests per turn, no customer_id from model.
"""
from __future__ import annotations

import json
import re

from .library.rules import topics
from .nlu_rules import ALLOWED, BRANCHES, missing_for

INTENTS = set(ALLOWED)
MEMORY_KEYS = {"preferred_branch", "favourite_genre", "contact_channel", "reading_format",
               "favourite_author"}
ID_PATTERNS = {"book_id": r"^B\d{3}$", "reservation_id": r"^R\d{4}$", "loan_id": r"^L\d{4}$"}
PII = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b[6-9]\d{9}\b")


def extract_json(text: str):
    """Tolerant JSON extraction: strips code fences / prose around one object."""
    if text is None:
        raise ValueError("empty output")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise ValueError("unbalanced JSON object")


def check(obj) -> tuple[dict, list[str], list[str]]:
    errors, repairs = [], []
    if not isinstance(obj, dict):
        return {}, ["output is not a JSON object"], repairs
    clean = {"requests": [], "confirmation": None, "out_of_scope": False,
             "memory": {"remember": [], "forget": [], "recall": False}}

    reqs = obj.get("requests", [])
    if not isinstance(reqs, list):
        errors.append("'requests' must be a list")
        reqs = []
    if len(reqs) > 4:
        errors.append("more than 4 requests in one turn")
    for i, r in enumerate(reqs[:4]):
        if not isinstance(r, dict):
            errors.append(f"requests[{i}] is not an object")
            continue
        intent = r.get("intent")
        if intent not in INTENTS:
            errors.append(f"requests[{i}].intent {intent!r} is not one of {sorted(INTENTS)}")
            continue
        slots = r.get("slots") or {}
        if not isinstance(slots, dict):
            errors.append(f"requests[{i}].slots must be an object")
            slots = {}
        if "customer_id" in slots:
            errors.append("customer_id must never be produced by the model")
        good = {}
        for k, v in slots.items():
            if v in (None, "", []):
                continue
            if k not in ALLOWED[intent]:
                repairs.append(f"dropped slot {k!r} not used by {intent}")
                continue
            if not isinstance(v, str):
                errors.append(f"slot {k} must be a string")
                continue
            v = v.strip()
            if k in ID_PATTERNS and not re.match(ID_PATTERNS[k], v.upper()):
                errors.append(f"slot {k}={v!r} has the wrong format")
                continue
            if k in ID_PATTERNS:
                v = v.upper()
            if k == "pickup_branch":
                match = [b for b in BRANCHES if b.lower() == v.lower()]
                if not match:
                    errors.append(f"pickup_branch {v!r} is not a branch ({', '.join(BRANCHES)})")
                    continue
                if match[0] != v:
                    repairs.append(f"normalised branch {v!r} -> {match[0]!r}")
                v = match[0]
            if k == "topic" and v not in topics():
                errors.append(f"topic {v!r} is not one of {topics()}")
                continue
            if len(v) > 80:
                errors.append(f"slot {k} is too long")
                continue
            good[k] = v
        model_missing = r.get("missing") or []
        code_missing = missing_for(intent, good)
        if sorted(model_missing) != sorted(code_missing):
            repairs.append(f"recomputed missing for {intent}: {model_missing} -> {code_missing}")
        clean["requests"].append({"intent": intent, "slots": good, "missing": code_missing,
                                  "model_missing": model_missing})

    conf = obj.get("confirmation")
    if conf not in (None, "yes", "no"):
        errors.append("confirmation must be 'yes', 'no' or null")
    else:
        clean["confirmation"] = conf
    oos = obj.get("out_of_scope", False)
    if not isinstance(oos, bool):
        errors.append("out_of_scope must be true/false")
    else:
        clean["out_of_scope"] = oos

    mem = obj.get("memory") or {}
    if not isinstance(mem, dict):
        errors.append("memory must be an object")
        mem = {}
    for item in mem.get("remember") or []:
        if not isinstance(item, dict) or item.get("key") not in MEMORY_KEYS:
            errors.append(f"memory.remember item {item!r} uses an unknown key")
            continue
        val = str(item.get("value", "")).strip()
        if not val or len(val) > 40:
            errors.append("memory value empty or too long")
            continue
        if PII.search(val):
            errors.append("memory value contains contact details; not stored")
            continue
        if item["key"] == "preferred_branch":
            match = [b for b in BRANCHES if b.lower() == val.lower()]
            if not match:
                errors.append(f"preferred_branch {val!r} is not a branch")
                continue
            val = match[0]
        clean["memory"]["remember"].append({"key": item["key"], "value": val})
    forget = mem.get("forget") or []
    clean["memory"]["forget"] = [str(f) for f in forget if str(f).strip()][:5]
    clean["memory"]["recall"] = bool(mem.get("recall", False))
    return clean, errors, repairs
