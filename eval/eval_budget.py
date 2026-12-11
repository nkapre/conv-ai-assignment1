"""Task 4a: token-budget handling, priority vs FIFO truncation (owner: Dev C).

Every agent prompt is assembled from sections (system, rules, state, scratch,
memory, summary, history) and fitted to `context_budget - reply_reserve`.
  priority  cut history first (keep newest), then summary, memory, scratch;
            system/rules/state are never cut
  fifo      cut cuttable sections from the front of the prompt (scratch
            first), the "naive" alternative
We run the suite at several budgets and read the `budget` events:
  over_budget   prompts still above budget after fitting
  lost_scratch  prompts where the agent's own earlier steps were cut
  lost_memory   prompts where saved memory was cut
  mean prompt tokens, suite pass rate (meaningful with a real LLM: the mock
  plans from structured meta, not from the prompt text)

  python -m eval.eval_budget --budgets 2048 2176 4096 [--agent-model ...]
"""
from __future__ import annotations

import argparse
import json

from servicemate.config import ROOT, Settings

from . import run_suite


def budget_stats(run_id: str, log_path) -> dict:
    n = over = lost_scratch = lost_memory = lost_history = 0
    tokens = 0
    for line in open(log_path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("run_id") != run_id or e["event"] != "budget":
            continue
        n += 1
        cut = e.get("cut") or {}
        over += bool(e.get("over_budget"))
        lost_scratch += cut.get("scratch", 0) > 0
        lost_memory += cut.get("memory", 0) > 0
        lost_history += cut.get("history", 0) > 0
        tokens += e.get("total_after", 0)
    d = max(1, n)
    return {"prompts": n, "over_budget": over, "cut_history_pct": round(100 * lost_history / d, 1),
            "lost_scratch_pct": round(100 * lost_scratch / d, 1), "lost_memory_pct": round(100 * lost_memory / d, 1),
            "mean_prompt_tokens": round(tokens / d)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", type=int, default=[2048, 2176, 4096])
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    rows = []
    for b in a.budgets:
        for strat in ("priority", "fifo"):
            s = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model, context_budget=b,
                                  budget_strategy=strat, use_cache=False)
            summ = run_suite.run(s, f"budget-{strat}-{b}", quiet=True)
            r = {"budget": b, "strategy": strat, "run_id": summ["run_id"],
                 "suite": f"{summ['passed']}/{summ['n']}", **budget_stats(summ["run_id"], s.log_path)}
            rows.append(r)
            print(f"budget={b:5} {strat:8} suite={r['suite']} prompts={r['prompts']} over={r['over_budget']} "
                  f"cut_hist={r['cut_history_pct']}% lost_scratch={r['lost_scratch_pct']}% "
                  f"lost_mem={r['lost_memory_pct']}% mean_tok={r['mean_prompt_tokens']}")
    out = ROOT / "results" / f"budget_{rows[0]['run_id']}.json"
    out.write_text(json.dumps({"rows": rows}, indent=1))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
