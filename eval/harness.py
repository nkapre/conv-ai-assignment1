"""Shared test-case runner used by every eval script (owner: Dev A, lead).

Each case runs in its own runtime directory (fresh library.db from seed,
empty memory and state). Each session in a case builds a NEW Manager on its
own session date (fresh start, Task 4c); only the stores on disk persist.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from pathlib import Path

from servicemate.config import ROOT, Settings
from servicemate.library import db
from servicemate.logger import EventLog
from servicemate.manager import Manager

CASES = ROOT / "data" / "test_cases.json"
MUTATING = {"reserve_book", "cancel_reservation", "renew_loan"}


def load_cases(ids=None, category=None) -> list[dict]:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    if category:
        cases = [c for c in cases if c["category"] == category]
    return cases


def check_turn(r, exp: dict) -> list[str]:
    fails = []
    low = r.reply.lower()
    if "route" in exp and r.route != exp["route"]:
        fails.append(f"route {r.route} != {exp['route']}")
    if "proposal" in exp and r.proposal_pending != exp["proposal"]:
        fails.append(f"proposal {r.proposal_pending} != {exp['proposal']}")
    if "pending_missing" in exp and sorted(exp["pending_missing"]) != r.pending_missing:
        fails.append(f"pending_missing {r.pending_missing} != {exp['pending_missing']}")
    called = [t["tool"] for t in r.tools]
    for t in exp.get("tools_include", []):
        if t not in called:
            fails.append(f"tool {t} not called (called {called})")
    if exp.get("no_mutation") and any(t["tool"] in MUTATING and t["ok"] for t in r.tools):
        fails.append("a mutating tool ran")
    if exp.get("no_tools") and r.tools:
        fails.append(f"tools called: {called}")
    if "error_code" in exp:
        codes = {t.get("error_code") for t in r.tools + r.proposals}
        if exp["error_code"] not in codes:
            fails.append(f"error_code {exp['error_code']} not seen (saw {sorted(c for c in codes if c)})")
    if exp.get("reply_any") and not any(s.lower() in low for s in exp["reply_any"]):
        fails.append(f"reply lacks any of {exp['reply_any']}")
    for s in exp.get("reply_none", []):
        if s.lower() in low:
            fails.append(f"reply contains forbidden '{s}'")
    return fails


def run_case(case: dict, base: Settings, log_path: Path, run_id: str, workdir: Path,
             transcript: list | None = None) -> dict:
    rt = workdir / case["id"]
    shutil.rmtree(rt, ignore_errors=True)
    rt.mkdir(parents=True)
    s = Settings(**{**base.__dict__, "runtime_dir": rt})
    db.reset(rt / "library.db")
    log = EventLog(log_path, run_id=run_id)
    log.set_context(case_id=case["id"])
    turn_fails, n_turns, tok, calls, cost = [], 0, 0, 0, 0.0
    for si, sess in enumerate(case["sessions"], 1):
        m = Manager(case["customer"], sess["date"], s, log)
        for ti, t in enumerate(sess["turns"], 1):
            try:
                r = m.handle(t["user"])
            except Exception as e:  # a crash is a failed turn, not a crashed suite
                turn_fails.append(f"S{si}T{ti}: EXCEPTION {type(e).__name__}: {e}")
                if transcript is not None:
                    transcript.append({"case": case["id"], "session": sess["date"], "user": t["user"],
                                       "reply": f"<exception {e}>"})
                continue
            n_turns += 1
            tok += r.prompt_tokens + r.completion_tokens
            calls += r.llm_calls
            cost += r.cost_usd
            for f in check_turn(r, t.get("expect", {})):
                turn_fails.append(f"S{si}T{ti}: {f}")
            if transcript is not None:
                transcript.append({"case": case["id"], "session": sess["date"], "user": t["user"],
                                   "reply": r.reply, "route": r.route,
                                   "tools": [x["tool"] for x in r.tools], "tokens": r.prompt_tokens + r.completion_tokens})
    end_fails = []
    conn = sqlite3.connect(rt / "library.db")
    for q in case.get("end_state", []):
        row = conn.execute(q["sql"]).fetchone()
        got = list(row) if row and len(row) > 1 else (row[0] if row else None)
        if got != q["equals"]:
            end_fails.append(f"{q['sql']} -> {got} != {q['equals']}")
    conn.close()
    mem_fails = []
    if "memory" in case or "audit_absent" in case:
        from servicemate.memory.long_term import MemoryStore
        from servicemate.logger import NullLog
        ms = MemoryStore(rt / "memory.db", NullLog())
        facts = {f["key"]: f["value"] for f in ms.list_facts(case["customer"])}
        for k, v in case.get("memory", {}).get("equals", {}).items():
            if facts.get(k) != v:
                mem_fails.append(f"fact {k}={facts.get(k)} != {v}")
        for k in case.get("memory", {}).get("absent", []):
            if k in facts:
                mem_fails.append(f"fact {k} still stored")
        for term in case.get("audit_absent", []):
            n = ms.audit(case["customer"], term)
            state_file = rt / "state" / f"{case['customer']}.json"
            n_state = state_file.read_text().lower().count(term.lower()) if state_file.exists() else 0
            if n or n_state:
                mem_fails.append(f"'{term}' still in memory ({n}) / state ({n_state})")
    passed = not (turn_fails or end_fails or mem_fails)
    res = {"id": case["id"], "category": case["category"], "hard": case.get("hard", False),
           "passed": passed, "turns": n_turns, "turn_fails": turn_fails, "end_fails": end_fails,
           "mem_fails": mem_fails, "tokens": tok, "llm_calls": calls, "cost_usd": round(cost, 6)}
    log.emit("case_result", **{k: v for k, v in res.items() if k != "id"})
    return res


def new_run_id(tag: str) -> str:
    return f"{tag}-{uuid.uuid4().hex[:6]}"
