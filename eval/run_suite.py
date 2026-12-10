"""Run the full test plan (owner: Dev A, lead).

  python -m eval.run_suite                                  # mock (development only)
  python -m eval.run_suite --nlu-model groq:llama-3.1-8b-instant --agent-model groq:llama-3.3-70b-versatile
  python -m eval.run_suite --agent-mode baseline --tag baseline
  python -m eval.run_suite --ids T05 T06

Writes results/suite_<run_id>.json and results/transcript_<run_id>.jsonl; every
LLM/tool call goes to logs/servicemate.jsonl with the same run_id.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

from servicemate.config import ROOT, Settings
from servicemate.logger import EventLog

from .harness import load_cases, new_run_id, run_case


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu-model"); ap.add_argument("--agent-model")
    ap.add_argument("--agent-mode", choices=["react", "baseline"])
    ap.add_argument("--nlu-mode", choices=["zero_shot", "few_shot"])
    ap.add_argument("--prompt-version"); ap.add_argument("--stm-strategy")
    ap.add_argument("--budget-strategy"); ap.add_argument("--context-budget", type=int)
    ap.add_argument("--no-cache", action="store_true"); ap.add_argument("--no-fast-path", action="store_true")
    ap.add_argument("--ids", nargs="*"); ap.add_argument("--category")
    ap.add_argument("--tag", default="suite"); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    s = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model, agent_mode=a.agent_mode,
                          nlu_mode=a.nlu_mode, prompt_version=a.prompt_version, stm_strategy=a.stm_strategy,
                          budget_strategy=a.budget_strategy, context_budget=a.context_budget,
                          use_cache=False if a.no_cache else None, fast_path=False if a.no_fast_path else None)
    summary = run(s, a.tag, ids=a.ids, category=a.category, quiet=a.quiet, argv=argv)
    if a.quiet:     # one line even when quiet, so a notebook or log shows the result
        print(f"{summary['passed']}/{summary['n']} passed | hard {summary['hard']} | run {summary['run_id']}")
    return summary


def run(s: Settings, tag: str, ids=None, category=None, quiet=False, argv=None) -> dict:
    run_id = new_run_id(tag)
    log = EventLog(s.log_path, run_id=run_id)
    log.run_header(s, argv)
    work = s.runtime_dir / "eval" / run_id
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    transcript, results = [], []
    for case in load_cases(ids, category):
        r = run_case(case, s, s.log_path, run_id, work, transcript)
        results.append(r)
        if not quiet:
            mark = "PASS" if r["passed"] else "FAIL"
            print(f"{mark} {r['id']:4} {case['category']:16} {case['title'][:58]:58} "
                  f"tok={r['tokens']:6} calls={r['llm_calls']}")
            for f in r["turn_fails"] + r["end_fails"] + r["mem_fails"]:
                print(f"      - {f}")
    by = defaultdict(lambda: [0, 0])
    for r in results:
        by[r["category"]][0] += r["passed"]; by[r["category"]][1] += 1
    summary = {"run_id": run_id, "settings": s.snapshot(), "n": len(results),
               "passed": sum(r["passed"] for r in results),
               "by_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by.items())},
               "hard": f"{sum(r['passed'] for r in results if r['hard'])}/{sum(r['hard'] for r in results)}",
               "tokens": sum(r["tokens"] for r in results), "llm_calls": sum(r["llm_calls"] for r in results),
               "cost_usd": round(sum(r["cost_usd"] for r in results), 6), "results": results}
    (out_dir / f"suite_{run_id}.json").write_text(json.dumps(summary, indent=1))
    with (out_dir / f"transcript_{run_id}.jsonl").open("w") as fh:
        for t in transcript:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    if not quiet:
        print(f"\n{summary['passed']}/{summary['n']} passed | hard {summary['hard']} | "
              f"{summary['by_category']} | tokens {summary['tokens']} | calls {summary['llm_calls']} | run {run_id}")
    return summary


if __name__ == "__main__":
    main()
