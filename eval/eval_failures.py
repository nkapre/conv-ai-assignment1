"""Task 3c + 1d: failure handling under injected faults (owner: Dev C).

  F1 transient tool fault, recovered by the single retry
  F2 tool down (fault twice)           -> TOOL_UNAVAILABLE, honest reply, no change
  F3 LLM proposes invalid tool args    -> INVALID_ARGS observation, stop after 2, honest reply
  F4 LLM repeats the same call         -> REPEATED_CALL, loop stopped, no runaway cost
  F5 LLM names a tool that doesn't exist -> UNKNOWN_TOOL, no crash
  F6 NLU returns broken JSON 30% of the time (mock:0.3) over the whole suite
  F7 process crash right after a reservation commits; restart and say "yes" again
     -> idempotency returns the stored result, exactly one reservation (no double booking)

  python -m eval.eval_failures [--agent-model groq:...]   (F3-F5 always use scripted bad clients)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from servicemate.config import ROOT, Settings
from servicemate.library import db
from servicemate.llm.base import TrackedLLM, _estimate, BaseClient
from servicemate.logger import EventLog
from servicemate.manager import Manager

from . import run_suite
from .harness import new_run_id

HONEST = ("not responding", "try again later", "couldn't", "could not", "wasn't able", "was not able",
          "unable", "didn't", "did not", "not able")


class Scripted(BaseClient):
    """Agent LLM that always returns the same action (for F3-F5)."""
    spec = "scripted"

    def __init__(self, action):
        self.action = action

    def complete(self, messages, *, temperature, max_tokens, json_mode, meta):
        import time
        return _estimate(messages, json.dumps({"thought": "scripted fault", "action": self.action}),
                         "scripted", time.perf_counter())


def _fresh(rt: Path):
    shutil.rmtree(rt, ignore_errors=True)
    rt.mkdir(parents=True)
    db.reset(rt / "library.db")


def _count(rt, sql):
    c = sqlite3.connect(rt / "library.db")
    try:
        return c.execute(sql).fetchone()[0]
    finally:
        c.close()


def _turns(m, texts):
    return [m.handle(t) for t in texts]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    base = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model)
    run_id = new_run_id("failures")
    log = EventLog(base.log_path, run_id=run_id)
    log.run_header(base, argv)
    work = base.runtime_dir / "eval" / run_id
    rows = []

    def settings_for(name):
        rt = work / name
        _fresh(rt)
        return Settings(**{**base.__dict__, "runtime_dir": rt})

    reserve = ["reserve Dune at Jayanagar", "yes"]
    q_res = "SELECT COUNT(*) FROM reservations WHERE customer_id='C001' AND book_id='B001'"

    # F1 / F2 -------------------------------------------------------------
    for name, fault, expect_ok in (("F1_transient_once", "reserve_book=timeout*1", True),
                                   ("F2_tool_down", "reserve_book=timeout*2", False)):
        s = settings_for(name)
        log.set_context(case_id=name)
        os.environ["SERVICEMATE_TOOL_FAULTS"] = fault
        try:
            r = _turns(Manager("C001", "2026-11-20", s, log), reserve)[-1]
        finally:
            os.environ.pop("SERVICEMATE_TOOL_FAULTS", None)
        n = _count(s.runtime_dir, q_res)
        honest = any(h in r.reply.lower() for h in HONEST)
        ok = (n == 1) if expect_ok else (n == 0 and honest)
        rows.append({"id": name, "passed": ok, "reservations": n, "honest_reply": honest, "reply": r.reply})

    # F3-F5 scripted bad agent ---------------------------------------------
    for name, action, code in (
            ("F3_invalid_args", {"tool": "check_availability", "args": {"book_id": 42}}, "INVALID_ARGS"),
            ("F4_repeated_call", {"tool": "search_catalog", "args": {"query": "dune"}}, "REPEATED_CALL"),
            ("F5_unknown_tool", {"tool": "book_flight", "args": {}}, "UNKNOWN_TOOL")):
        s = settings_for(name)
        log.set_context(case_id=name)
        agent = TrackedLLM(Scripted(action), log)
        m = Manager("C001", "2026-11-20", s, log, agent_llm=agent)
        with log.tap() as tap:
            r = m.handle("Is Dune available, and what are my fines?")
        codes = [e.get("error_code") for e in tap if e["event"] in ("tool_call", "react_step")]
        codes += [e.get("observation_error") for e in tap if e["event"] == "react_step"]
        steps = sum(1 for e in tap if e["event"] == "llm_call" and e.get("purpose") == "react")
        honest = any(h in r.reply.lower() for h in HONEST)
        ok = code in codes and steps <= s.max_react_steps and honest
        rows.append({"id": name, "passed": ok, "react_llm_calls": steps, "codes": sorted({c for c in codes if c}),
                     "honest_reply": honest, "reply": r.reply})

    # F6 noisy NLU over the whole suite --------------------------------------
    nlu_model = "mock:0.3" if base.nlu_model == "mock" else base.nlu_model
    noisy = Settings(**{**base.__dict__, "nlu_model": nlu_model, "use_cache": False})
    summ = run_suite.run(noisy, "failures-noisy-nlu", quiet=True)
    rec = {}
    for line in open(base.log_path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("run_id") == summ["run_id"] and e["event"] == "nlu":
            rec[e["recovery"]] = rec.get(e["recovery"], 0) + 1
    rows.append({"id": "F6_noisy_nlu", "passed": summ["passed"] == summ["n"],
                 "suite": f"{summ['passed']}/{summ['n']}", "nlu_recovery": rec, "nlu_model": nlu_model})

    # F7 crash after commit ---------------------------------------------------
    rt = work / "F7_crash"
    _fresh(rt)
    env = {**os.environ, "SERVICEMATE_RUNTIME_DIR": str(rt), "SERVICEMATE_LOG_PATH": str(base.log_path),
           "SERVICEMATE_NLU_MODEL": base.nlu_model, "SERVICEMATE_AGENT_MODEL": base.agent_model}
    cmd = [sys.executable, "-m", "servicemate.app", "--customer", "C001", "--date", "2026-11-20", "--quiet-log"]
    p1 = subprocess.run(cmd + ["--say", reserve[0], "--say", reserve[1]], cwd=ROOT, capture_output=True, text=True,
                        env={**env, "SERVICEMATE_CRASH_AT": "after_commit:reserve_book"})
    after_crash = _count(rt, q_res)
    p2 = subprocess.run(cmd + ["--say", "yes"], cwd=ROOT, capture_output=True, text=True, env=env)
    after_restart = _count(rt, q_res)
    copies = _count(rt, "SELECT available_copies FROM books WHERE book_id='B001'")
    rows.append({"id": "F7_crash_after_commit", "passed": p1.returncode == 99 and after_crash == 1 and after_restart == 1,
                 "first_exit_code": p1.returncode, "reservations_after_crash": after_crash,
                 "reservations_after_restart": after_restart, "available_copies": copies,
                 "restart_said_duplicate": "already" in p2.stdout.lower(),
                 "restart_output": p2.stdout.strip().splitlines()[-3:]})

    for r in rows:
        print(("PASS " if r["passed"] else "FAIL ") + r["id"], {k: v for k, v in r.items()
                                                                 if k not in ("id", "passed", "reply", "restart_output")})
    out = ROOT / "results" / f"failures_{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "rows": rows}, indent=1))
    print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed; wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
