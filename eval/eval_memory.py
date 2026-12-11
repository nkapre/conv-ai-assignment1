"""Task 4b + 4d: short-term strategies and long-term memory designs (owner: Dev C).

Part 1 - short-term (within one session). One 13-turn session; early turns
carry three probe facts (a title asked about, a reservation declined, a
branch). After every turn we measure the history tokens the strategy puts in
the prompt; at the end we check which probe facts are still in the prompt
(summary + verbatim turns) of the context the next agent prompt would carry.
  strategies: full | window | summary_window

Part 2 - long-term (across sessions). A synthetic member history of N
episodes over 90 days plus facts and session summaries; 12 queries each with
one gold item. Designs compared:
  hybrid (recency + importance + relevance, default) | recency | relevance | dump (no ranking)
Metrics: hit@k, tokens of memory text in the prompt, and growth of "dump"
as N increases.

  python -m eval.eval_memory [--agent-model ...] [--nlu-model ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import date, timedelta

from servicemate.config import ROOT, Settings
from servicemate.library import db
from servicemate.logger import EventLog, NullLog
from servicemate.manager import Manager
from servicemate.memory import short_term
from servicemate.memory.long_term import MemoryStore, memory_text
from servicemate.tokens import count_tokens

from .harness import new_run_id

SESSION = ["Is Foundation available?", "reserve The Hobbit at Koramangala", "no",
           "what are my fines?", "show my loans", "what is the late fine?", "how many renewals can I do?",
           "show my reservations", "how long is a hold kept?", "is there a fee to cancel?",
           "search for books by Ursula K. Le Guin", "what is the loan period?", "what are my fines?"]
PROBES = ["Foundation", "Hobbit", "Koramangala"]


def stm(base: Settings, log, work) -> list[dict]:
    rows = []
    for strat in ("full", "window", "summary_window"):
        rt = work / f"stm_{strat}"
        shutil.rmtree(rt, ignore_errors=True)
        rt.mkdir(parents=True)
        db.reset(rt / "library.db")
        s = Settings(**{**base.__dict__, "runtime_dir": rt, "stm_strategy": strat, "use_cache": False,
                        "briefing": False})
        log.set_context(case_id=f"stm_{strat}")
        m = Manager("C001", "2026-11-20", s, log)
        per_turn, summ_calls = [], 0
        for t in SESSION:
            m.handle(t)
            # what the NEXT agent prompt would carry (summary is refreshed lazily, as in the manager)
            with log.tap() as tap:
                summary, recent, st = short_term.history_text(m.st, s, m.agent_llm, log)
            summ_calls += sum(1 for e in tap if e["event"] == "llm_call" and e.get("purpose") == "summarize")
            per_turn.append(st["history_tokens"] + st["summary_tokens"])
        ctx = (summary + "\n" + recent).lower()
        kept = [p for p in PROBES if p.lower() in ctx]
        rows.append({"strategy": strat, "window_turns": s.window_turns, "turns": len(SESSION),
                     "history_tokens_mean": round(sum(per_turn) / len(per_turn)), "history_tokens_max": max(per_turn),
                     "history_tokens_last": per_turn[-1], "turns_dropped": st["turns_dropped"],
                     "summarize_calls": summ_calls, "probes_retained": f"{len(kept)}/{len(PROBES)}", "kept": kept})
    return rows


EPISODE_POOL = [("reserve", 7, "reserved '{t}' at {b}"), ("renew", 6, "renewed '{t}'"),
                ("refused", 5, "renew_loan refused (OVERDUE) for '{t}'"), ("info", 2, "asked about the {p} rule"),
                ("info", 2, "checked fines (Rs 0 due)"), ("declined", 3, "declined to reserve '{t}' at {b}")]
TITLES = ["Dune", "Sapiens", "Foundation", "The Hobbit", "Clean Code", "Atomic Habits", "Project Hail Mary",
          "The Guide", "Malgudi Days", "Educated", "The Dispossessed", "Wings of Fire"]
BRANCHES = ["Koramangala", "Indiranagar", "Jayanagar"]
POLICY = ["late fine", "renewals", "hold", "loan period"]


def build_store(ms: MemoryStore, cid: str, n: int, today: date) -> list[dict]:
    """Deterministic synthetic history; returns gold queries pointing at specific episodes."""
    ms.upsert_fact(cid, "preferred_branch", "Jayanagar", (today - timedelta(days=60)).isoformat(), "s0")
    ms.upsert_fact(cid, "reading_format", "ebook", (today - timedelta(days=30)).isoformat(), "s0")
    queries = []
    for i in range(n):
        kind, imp, tpl = EPISODE_POOL[(i * 7) % len(EPISODE_POOL)]
        t, b, p = TITLES[i % len(TITLES)], BRANCHES[i % 3], POLICY[i % 4]
        day = today - timedelta(days=90 - int(90 * i / max(1, n)))
        text = tpl.format(t=t, b=b, p=p)
        ms.add_episode(cid, day.isoformat(), kind, text, imp)
        if kind in ("reserve", "renew", "refused") and len(queries) < 12 and t not in {q["gold"] for q in queries}:
            q = {"reserve": f"Did I reserve {t} before?", "renew": f"have I renewed {t}?",
                 "refused": f"why couldn't I renew {t}"}[kind]
            queries.append({"q": q, "gold": t})
    ms.save_summary(cid, (today - timedelta(days=10)).isoformat(), "asked about fines and renewed a book")
    return queries


def ltm(work, n_values=(12, 40, 120)) -> list[dict]:
    rows = []
    today = date(2026, 12, 10)
    for n in n_values:
        path = work / f"ltm_{n}.db"
        path.unlink(missing_ok=True)
        ms = MemoryStore(path, NullLog())
        queries = build_store(ms, "C001", n, today)
        for mode in ("hybrid", "recency", "relevance", "dump"):
            hits, toks = 0, 0
            for q in queries:
                items = ms.retrieve("C001", q["q"], today.isoformat(), mode=mode, k=5)
                hits += any(q["gold"].lower() in i["text"].lower() for i in items)
                toks += count_tokens(memory_text(items))
            rows.append({"episodes": n, "mode": mode, "queries": len(queries),
                         "hit_at_5": round(hits / max(1, len(queries)), 3),
                         "memory_tokens_mean": round(toks / max(1, len(queries)))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    base = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model)
    run_id = new_run_id("memory")
    log = EventLog(base.log_path, run_id=run_id)
    log.run_header(base, argv)
    work = base.runtime_dir / "eval" / run_id
    work.mkdir(parents=True, exist_ok=True)
    s_rows = stm(base, log, work)
    for r in s_rows:
        print(f"STM {r['strategy']:15} mean={r['history_tokens_mean']:5} max={r['history_tokens_max']:5} "
              f"dropped={r['turns_dropped']:2} summarize_calls={r['summarize_calls']} probes={r['probes_retained']}")
    l_rows = ltm(work)
    for r in l_rows:
        print(f"LTM n={r['episodes']:4} {r['mode']:9} hit@5={r['hit_at_5']:.2f} mem_tokens={r['memory_tokens_mean']}")
    out = ROOT / "results" / f"memory_{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "settings": base.snapshot(), "short_term": s_rows,
                               "long_term": l_rows}, indent=1))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
