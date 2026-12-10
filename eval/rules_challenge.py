"""Task 6a, V20 special challenge "Changing rules" (owner: Dev A, lead).

Two layers of evidence:
  1. Boundary matrix at TOOL level (no LLM): every versioned rule is exercised
     on the day before and the day of the change, and the tool's answer is
     compared with the value the rule table says is in force that day.
  2. The changing_rules test cases run end-to-end through the agent (any model).

  python -m eval.rules_challenge [--nlu-model ... --agent-model ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from servicemate.config import ROOT, Settings
from servicemate.library import db
from servicemate.library import rules as R
from servicemate.library.tools import ToolContext, ToolRegistry
from servicemate.logger import NullLog

from . import run_suite

BEFORE, AFTER = "2026-11-30", "2026-12-01"


def _reg(cid, day, rt):
    db.reset(rt / "library.db")
    return ToolRegistry(ToolContext(cid, day, rt / "library.db", f"rc-{day}", NullLog()))


def probes(rt: Path) -> list[dict]:
    rows = []

    def add(rule, day, expected, got, how):
        rows.append({"rule": rule, "date": day, "expected": expected, "got": got, "ok": expected == got, "probe": how})

    for day in (BEFORE, AFTER):
        # late fine: C003 owes per-day fines; compare the rate the tool used on `day`
        f = _reg("C003", day, rt).call("check_fines", {})
        rates = sorted({seg["rate"] for ln in f.get("overdue_loans", []) for seg in ln.get("rate_segments", [])
                        if seg["to"] == day})
        add("late_fine_per_day", day, [R.value("late_fine_per_day", day)], rates, "check_fines C003, rate on that day")
        # max renewals: C002 L1004 already renewed once
        p = _reg("C002", day, rt).propose("renew_loan", {"loan_id": "L1004"})
        allowed = not isinstance(p, dict)
        add("max_renewals", day, R.value("max_renewals", day) > 1, allowed, "renew L1004 (1 renewal used)")
        # loan period: renewal extends the due date by the period in force
        p = _reg("C001", day, rt).propose("renew_loan", {"loan_id": "L1002"})
        add("loan_period_days", day, R.value("loan_period_days", day),
            None if isinstance(p, dict) else p.preview.get("loan_period_days"), "renew L1002 preview extension")
        # hold days: reserve an available copy, read the hold length
        p = _reg("C001", day, rt).propose("reserve_book", {"book_id": "B014", "pickup_branch": "Jayanagar"})
        add("reservation_hold_days", day, R.value("reservation_hold_days", day),
            None if isinstance(p, dict) else p.preview.get("hold_days_rule"), "reserve B014 preview hold")
        # cancel fee for a READY hold: C002 R2001 (ready)
        p = _reg("C002", day, rt).propose("cancel_reservation", {"reservation_id": "R2001"})
        add("ready_cancel_fee", day, R.value("ready_cancel_fee", day),
            None if isinstance(p, dict) else p.preview.get("fee"), "cancel R2001 (ready) preview fee")
        # fine block: C003 owes ~70-75
        p = _reg("C003", day, rt).propose("reserve_book", {"book_id": "B014", "pickup_branch": "Jayanagar"})
        blocked = isinstance(p, dict) and p.get("error_code") == "BLOCKED_BY_FINES"
        owed = f.get("total")
        add("fine_block_limit", day, owed > R.value("fine_block_limit", day), blocked,
            f"reserve as C003 (owes {owed})")
        # policy answers quote the value in force and announce the coming change
        pol = _reg("C001", day, rt).call("get_policy", {"topic": "late_fine"})
        txt = " ".join(pol.get("rules", []))
        add("policy_text", day, True, f"{R.value('late_fine_per_day', day):g} INR" in txt,
            "get_policy late_fine quotes the value in force")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    rt = Path(tempfile.mkdtemp(prefix="rules_"))
    rows = probes(rt)
    shutil.rmtree(rt, ignore_errors=True)
    for r in rows:
        print(("ok  " if r["ok"] else "BAD ") + f"{r['rule']:22} {r['date']}  expected={r['expected']!s:8} "
              f"got={r['got']!s:8} ({r['probe']})")
    s = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model)
    summ = run_suite.run(s, "rules-challenge", category="changing_rules", quiet=True)
    print(f"\nboundary matrix {sum(r['ok'] for r in rows)}/{len(rows)} | end-to-end changing_rules "
          f"{summ['passed']}/{summ['n']} (run {summ['run_id']})")
    out = ROOT / "results" / f"rules_{summ['run_id']}.json"
    out.write_text(json.dumps({"matrix": rows, "suite": {k: summ[k] for k in ("run_id", "passed", "n", "settings")},
                               "failed": [r["id"] for r in summ["results"] if not r["passed"]]}, indent=1))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
