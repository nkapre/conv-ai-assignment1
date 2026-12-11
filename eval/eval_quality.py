"""Task 6b: measure the own improvement, the session-start briefing (owner: Dev C).

Scenario set: every (member, session date) pair below starts a NEW session
after an earlier visit. For each we know from the data what a well-informed
member should hear at the start: rule changes since the last visit,
overdue / due-soon loans, ready holds. We run the first turn with the
briefing OFF and ON and score:
  informed      the reply mentions every expected item
  extra_turns   follow-up questions the member would need to discover the items
                (one per missing item; read-only tool calls the agent did not make)
  llm_tokens    extra LLM tokens the feature costs (expected 0: briefing is code)
Also runs the 'returning' test category with the feature on and off.

  python -m eval.eval_quality [--nlu-model ...]
"""
from __future__ import annotations

import argparse
import json
import shutil

from servicemate.config import ROOT, Settings
from servicemate.library import db
from servicemate.logger import EventLog
from servicemate.manager import Manager

from . import run_suite
from .harness import new_run_id

# member, first visit, return date, opening message, expected mentions in first reply
# (derived from data/seed/library.json: loans overdue or due within 3 days, ready holds, rule changes)
SCENARIOS = [
    ("C001", "2026-11-20", "2026-12-01", "hi", ["changed", "sapiens"]),
    ("C002", "2026-11-25", "2026-12-02", "what are my fines?", ["changed", "atomic habits", "dune", "clean code"]),
    ("C003", "2026-11-20", "2026-12-01", "renew Project Hail Mary", ["changed", "project hail mary"]),
    ("C005", "2026-11-28", "2026-11-30", "hello", ["dune"]),
    ("C002", "2026-12-01", "2026-12-04", "show my reservations", ["clean code", "dune"]),
    ("C001", "2026-12-02", "2026-12-07", "what is the late fine?", ["the guide", "sapiens"]),
]


def run(base: Settings, on: bool, log, work) -> list[dict]:
    rows = []
    for i, (cid, first, ret, msg, expect) in enumerate(SCENARIOS):
        rt = work / f"q_{on}_{i}"
        shutil.rmtree(rt, ignore_errors=True)
        rt.mkdir(parents=True)
        db.reset(rt / "library.db")
        s = Settings(**{**base.__dict__, "runtime_dir": rt, "briefing": on})
        log.set_context(case_id=f"quality_{'on' if on else 'off'}_{i}")
        Manager(cid, first, s, log).handle("hi")                 # earlier visit sets last_seen
        with log.tap() as tap:
            r = Manager(cid, ret, s, log).handle(msg)
        low = r.reply.lower()
        missing = [e for e in expect if e not in low]
        rows.append({"member": cid, "last_seen": first, "date": ret, "message": msg, "informed": not missing,
                     "missing": missing, "extra_turns": len(missing),
                     "llm_tokens": sum(e.get("prompt_tokens", 0) + e.get("completion_tokens", 0)
                                       for e in tap if e["event"] == "llm_call"),
                     "reply": r.reply[:400]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    base = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model, use_cache=False)
    run_id = new_run_id("quality")
    log = EventLog(base.log_path, run_id=run_id)
    log.run_header(base, argv)
    work = base.runtime_dir / "eval" / run_id
    out = {"run_id": run_id}
    for on in (False, True):
        rows = run(base, on, log, work)
        key = "briefing_on" if on else "briefing_off"
        n = len(rows)
        out[key] = {"informed": f"{sum(r['informed'] for r in rows)}/{n}",
                    "extra_turns": sum(r["extra_turns"] for r in rows),
                    "llm_tokens": sum(r["llm_tokens"] for r in rows), "rows": rows}
        s = Settings(**{**base.__dict__, "briefing": on})
        summ = run_suite.run(s, f"quality-{key}", category="returning", quiet=True)
        out[key]["returning_suite"] = f"{summ['passed']}/{summ['n']}"
        print(f"{key:13} informed={out[key]['informed']} extra_turns_needed={out[key]['extra_turns']} "
              f"llm_tokens={out[key]['llm_tokens']} returning_suite={out[key]['returning_suite']}")
        for r in rows:
            if r["missing"]:
                print(f"    {r['member']} {r['date']}: missing {r['missing']}")
    p = ROOT / "results" / f"quality_{run_id}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
