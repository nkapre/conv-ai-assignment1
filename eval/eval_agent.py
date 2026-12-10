"""Task 3d: ReAct agent vs fixed-pipeline baseline (owner: Dev A, lead).

Runs the agent-relevant test categories twice with the same NLU model:
  react     LLM chooses each tool step (Thought -> Action -> Observation)
  baseline  hard-coded plan per intent, no retry on did_you_mean, aborts the
            remaining requests after the first failure
and compares pass rate, tool calls, LLM calls, tokens and cost per case.

  python -m eval.eval_agent --agent-model groq:llama-3.3-70b-versatile --nlu-model groq:llama-3.1-8b-instant
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from servicemate.config import ROOT, Settings

from . import run_suite
from .harness import load_cases

CATEGORIES = ("multi_ask", "multi_step", "rule_refusal", "changing_rules", "missing_details")


def tool_calls(run_id: str, log_path) -> dict:
    per_case = defaultdict(int)
    for line in open(log_path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("run_id") == run_id and e["event"] == "tool_call":
            per_case[e.get("case_id")] += 1
    return per_case


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    a = ap.parse_args(argv)
    ids = [c["id"] for c in load_cases() if c["category"] in CATEGORIES]
    rows = []
    for mode in ("react", "baseline"):
        s = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model, agent_mode=mode)
        summ = run_suite.run(s, f"agent-{mode}", ids=ids, quiet=True)
        tc = tool_calls(summ["run_id"], s.log_path)
        res = summ["results"]
        n = len(res)
        rows.append({"mode": mode, "run_id": summ["run_id"], "n": n, "passed": summ["passed"],
                     "pass_rate": round(summ["passed"] / n, 3), "hard": summ["hard"],
                     "tool_calls_per_case": round(sum(tc.values()) / n, 2),
                     "llm_calls_per_case": round(summ["llm_calls"] / n, 2),
                     "tokens_per_case": round(summ["tokens"] / n),
                     "cost_usd": summ["cost_usd"], "by_category": summ["by_category"],
                     "failed": [r["id"] for r in res if not r["passed"]]})
        r = rows[-1]
        print(f"{mode:9} pass {r['passed']}/{n} hard {r['hard']} tools/case {r['tool_calls_per_case']} "
              f"llm/case {r['llm_calls_per_case']} tok/case {r['tokens_per_case']} failed {r['failed']}")
    p = ROOT / "results" / f"agent_{rows[0]['run_id']}.json"
    p.write_text(json.dumps({"agent_model": s.agent_model, "nlu_model": s.nlu_model, "rows": rows}, indent=1))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
