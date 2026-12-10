"""Task 1(d): show the agent lifecycle with real output and tokens per step (owner: Dev B).

understand (NLU call) -> plan (ReAct thought) -> act (tool call) -> observe
(tool result) -> ... -> respond, for chosen requests. Model output text is
printed to the console for the report but NOT written to the event log
(privacy rule P4); the log has the matching llm_call lines (same output_sha).

  python -m eval.lifecycle_trace --agent-model groq:llama-3.3-70b-versatile --nlu-model groq:llama-3.1-8b-instant
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil

from servicemate.config import ROOT, Settings
from servicemate.library import db
from servicemate.logger import EventLog
from servicemate.manager import Manager

from .harness import new_run_id

SCENARIOS = [
    ("C001", "2026-11-25", ["reserve Dnue at Jayanagar", "yes"]),   # multi-step + recovery
    ("C001", "2026-11-25", ["How much do I owe in fines?"]),                             # workflow, no agent
    ("C002", "2026-12-01", ["renew Clean Code and tell me the cancellation fee"]),       # refusal by new rule
]


def _short(x, n=150):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 3] + "..."


def trace(m: Manager, text: str, log) -> list[dict]:
    texts = {}
    for llm in {id(m.nlu_llm): m.nlu_llm, id(m.agent_llm): m.agent_llm}.values():
        orig = llm.complete

        def wrapped(*a, _orig=orig, **k):
            r = _orig(*a, **k)
            texts[hashlib.sha256(r.text.encode()).hexdigest()[:10]] = r.text
            return r
        llm.complete = wrapped
    with log.tap() as tap:
        r = m.handle(text)
    rows = []
    for e in tap:
        if e["event"] == "llm_call":
            out = texts.get(e.get("output_sha"), "")
            stage = {"nlu": "understand", "nlu_repair": "understand (repair)", "react": "plan",
                     "respond": "respond", "summarize": "memory (summarize)"}.get(e["purpose"], e["purpose"])
            if e["purpose"] == "react":
                try:
                    o = json.loads(out)
                    stage = "respond (final_answer)" if "final_answer" in o else "plan -> act"
                    out = o.get("thought", "") + " | " + _short(o.get("action") or o.get("final_answer"), 90)
                except json.JSONDecodeError:
                    stage = "plan (invalid output)"
            rows.append({"stage": stage, "detail": _short(out), "prompt_tok": e["prompt_tokens"],
                         "completion_tok": e["completion_tokens"], "latency_ms": e["latency_ms"]})
        elif e["event"] == "tool_call":
            res = e.get("result") or {}
            rows.append({"stage": "propose (dry run)" if e.get("dry_run") else "act + observe",
                         "detail": f"{e['tool']}({_short(e['args'], 60)}) -> ok={e['ok']} "
                                   f"{e.get('error_code') or ''} {_short(res, 70)}",
                         "prompt_tok": 0, "completion_tok": 0, "latency_ms": e.get("latency_ms")})
        elif e["event"] == "guard":
            rows.append({"stage": "check reply", "detail": f"guard {e['kind']} replaced the model text",
                         "prompt_tok": 0, "completion_tok": 0, "latency_ms": None})
    # the turn totals are already split over the steps above; keep them as a cross-check only
    rows.append({"stage": "reply to customer", "detail": _short(r.reply, 300), "prompt_tok": 0,
                 "completion_tok": 0, "latency_ms": None, "route": r.route,
                 "turn_total_tok": r.prompt_tokens + r.completion_tokens})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    base = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model, use_cache=False, briefing=False)
    run_id = new_run_id("lifecycle")
    log = EventLog(base.log_path, run_id=run_id)
    log.run_header(base, argv)
    out = []
    for i, (cid, day, turns) in enumerate(SCENARIOS, 1):
        rt = base.runtime_dir / "eval" / run_id / f"L{i}"
        shutil.rmtree(rt, ignore_errors=True)
        rt.mkdir(parents=True)
        db.reset(rt / "library.db")
        s = Settings(**{**base.__dict__, "runtime_dir": rt})
        log.set_context(case_id=f"lifecycle_{i}")
        m = Manager(cid, day, s, log)
        for t in turns:
            rows = trace(m, t, log)
            out.append({"scenario": i, "member": cid, "date": day, "user": t, "steps": rows})
            print(f"\n=== L{i} {cid} {day} | customer: {t}  [route={rows[-1]['route']}]")
            print(f"{'stage':24} {'in':>5} {'out':>4}  detail")
            for r in rows[:-1]:
                print(f"{r['stage']:24} {r['prompt_tok']:5} {r['completion_tok']:4}  {r['detail']}")
            print(f"{'TOTAL':24} {rows[-1]['prompt_tok']:5} {rows[-1]['completion_tok']:4}  reply: {rows[-1]['detail']}")
    p = ROOT / "results" / f"lifecycle_{run_id}.json"
    p.write_text(json.dumps({"run_id": run_id, "settings": base.snapshot(), "traces": out}, indent=1))
    print("\nwrote", p.relative_to(ROOT), "| log run_id", run_id)


if __name__ == "__main__":
    main()
