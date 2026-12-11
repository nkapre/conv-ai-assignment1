"""Build report/tables.md from the newest results/*.json of each kind (owner: Dev C).

Every number in the report comes from here, so it can be regenerated after
the real-model runs:  python -m eval.report_tables
Suite runs are grouped by (nlu_model, agent_model, agent_mode, prompt_version,
nlu_mode) so the model / prompting comparison tables (Tasks 2, 5a) fill
themselves in as you run more configurations.
"""
from __future__ import annotations

import glob
import json
import os
import re

from servicemate.config import ROOT

R = ROOT / "results"
INTERNAL = ("budget-", "failures-", "quality-", "agent-", "rules-", "regress")


def latest(prefix: str):
    files = glob.glob(str(R / f"{prefix}*.json"))
    return json.load(open(max(files, key=os.path.getmtime))) if files else None


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def suites() -> str:
    groups = {}
    for f in sorted(glob.glob(str(R / "suite_*.json")), key=os.path.getmtime):
        d = json.load(open(f))
        st = d["settings"]
        key = (st["nlu_model"], st["agent_model"], st["agent_mode"], st["prompt_version"], st["nlu_mode"],
               st.get("use_cache"), st.get("fast_path"), st.get("budget_strategy"), st.get("context_budget"))
        if d["n"] == len(json.load(open(ROOT / "data" / "test_cases.json"))["cases"]) \
                and not d["run_id"].startswith(INTERNAL):   # full-suite runs made with eval.run_suite only
            groups[key] = d         # newest wins
    rows = [[k[0], k[1], k[2], k[3], k[4], f"{d['passed']}/{d['n']}", d["hard"],
             round(d["tokens"] / max(1, sum(r["turns"] for r in d["results"]))), d["llm_calls"],
             f"{d['cost_usd']:.4f}", d["run_id"]] for k, d in groups.items()]
    return table(["NLU model", "agent model", "agent", "prompt", "NLU mode", "pass", "hard", "tok/turn",
                  "LLM calls", "USD", "run"], rows)


def main():
    parts = ["# Generated tables (do not edit by hand; run `python -m eval.report_tables`)\n"]
    parts += ["## T1 Test suite runs (Tasks 2, 5a)\n", suites(), ""]
    main_runs = [f for f in glob.glob(str(R / "suite_suite-*.json"))
                 if re.fullmatch(r"suite_suite-[0-9a-f]{6}\.json", os.path.basename(f))]   # main model, not v1/alt/nocache
    d = json.load(open(max(main_runs, key=os.path.getmtime))) if main_runs else None
    if d:
        parts += [f"Per category, run {d['run_id']}:\n",
                  table(["category", "passed"], sorted(d["by_category"].items())), ""]
    d = latest("nlu_")
    if d:
        rows = [[r["model"], r["mode"], r["temperature"], r["all"]["first_try_valid"], r["all"]["intent_acc"],
                 r["all"]["slot_f1"], r["all"]["exact"], r["hard"]["exact"],
                 ", ".join(f"{k}:{v}" for k, v in r["recovery"].items()), r["tokens"]] for r in d["results"]]
        parts += ["## T2 NLU structured output and prompting (Tasks 1b, 2)\n",
                  table(["model", "prompt", "T", "valid 1st try", "intent acc", "slot F1", "exact",
                         "hard exact", "recovery", "tokens"], rows), ""]
    d = latest("agent_")
    if d:
        rows = [[r["mode"], f"{r['passed']}/{r['n']}", r["hard"], r["tool_calls_per_case"],
                 r["llm_calls_per_case"], r["tokens_per_case"], ", ".join(r["failed"]) or "-"] for r in d["rows"]]
        parts += [f"## T3 ReAct vs baseline (Task 3d) - agent model {d['agent_model']}\n",
                  table(["agent", "pass", "hard", "tool calls/case", "LLM calls/case", "tokens/case", "failed"],
                        rows), ""]
    d = latest("failures_")
    if d:
        rows = [[r["id"], "PASS" if r["passed"] else "FAIL",
                 "; ".join(f"{k}={v}" for k, v in r.items() if k not in ("id", "passed", "reply", "restart_output"))]
                for r in d["rows"]]
        parts += ["## T4 Failure injection (Tasks 1d, 3c)\n", table(["scenario", "result", "evidence"], rows), ""]
    d = latest("memory_")
    if d:
        rows = [[r["strategy"], r["history_tokens_mean"], r["history_tokens_max"], r["turns_dropped"],
                 r["summarize_calls"], r["probes_retained"]] for r in d["short_term"]]
        parts += ["## T5 Short-term memory strategies (Task 4b)\n",
                  table(["strategy", "mean hist tok", "max hist tok", "turns dropped", "summarize calls",
                         "probe facts kept"], rows), ""]
        rows = [[r["episodes"], r["mode"], r["hit_at_5"], r["memory_tokens_mean"]] for r in d["long_term"]]
        parts += ["## T6 Long-term memory designs (Task 4d)\n",
                  table(["stored episodes", "design", "hit@5", "memory tokens/prompt"], rows), ""]
    d = latest("budget_")
    if d:
        rows = [[r["budget"], r["strategy"], r["suite"], r["cut_history_pct"], r["lost_scratch_pct"],
                 r["lost_memory_pct"], r["over_budget"], r["mean_prompt_tokens"]] for r in d["rows"]]
        parts += ["## T7 Token budget, priority vs FIFO (Task 4e)\n",
                  table(["budget", "strategy", "suite", "% prompts history cut", "% scratch cut", "% memory cut",
                         "over budget", "mean prompt tok"], rows), ""]
    d = latest("rules_")
    if d:
        rows = [[r["rule"], r["date"], r["expected"], r["got"], "ok" if r["ok"] else "WRONG"] for r in d["matrix"]]
        parts += [f"## T8 Changing rules boundary matrix (Task 6a); end-to-end changing_rules "
                  f"{d['suite']['passed']}/{d['suite']['n']}\n",
                  table(["rule", "date", "rule table says", "system did", "check"], rows), ""]
    d = latest("quality_")
    if d:
        rows = [[k, d[k]["informed"], d[k]["extra_turns"], d[k]["llm_tokens"], d[k]["returning_suite"]]
                for k in ("briefing_off", "briefing_on")]
        parts += ["## T9 Own improvement: session briefing (Task 6b)\n",
                  table(["condition", "members informed", "follow-up turns needed", "LLM tokens", "returning cases"],
                        rows), ""]
    d = latest("cost_")
    if d:
        rows = [[x["nlu_model"], x["agent_model"], f"{x['usd_per_turn']:.6f}"] +
                [f"{v:,.0f}" for v in x["inr_per_month"].values()] for x in d["designs"]]
        vols = list(d["designs"][0]["inr_per_month"].keys())
        bp = d["run"]["by_purpose"]
        parts += [f"## T10 Cost estimate (Task 5c) from run {d['run']['run_id']} "
                  f"({d['run']['turns']} turns, usage {d['run']['usage_source']}, "
                  f"{d['turns_per_conversation']} turns/conversation)\n",
                  table(["purpose", "calls", "prompt tok", "completion tok"],
                        [[p, b["calls"], b["prompt"], b["completion"]] for p, b in sorted(bp.items())]), "",
                  table(["NLU model", "agent model", "USD/turn"] + [f"INR/month @ {v} conv" for v in vols], rows), ""]
        if "compare" in d:
            c = d["compare"]
            parts += [f"Optimisation (Task 5b): tokens/turn {c['this_tokens_per_turn']:.0f} with cache + fast path "
                      f"vs {c['tokens_per_turn']:.0f} without ({100 * (1 - c['this_tokens_per_turn'] / c['tokens_per_turn']):.1f}% fewer).", ""]
    d = latest("lifecycle_")
    if d:
        t = d["traces"][0]
        rows = [[i, x["stage"], x["detail"][:70].replace("|", "/"), x["prompt_tok"], x["completion_tok"]]
                for i, x in enumerate(t["steps"], 1)]
        parts += [f"## T11 Request lifecycle (Task 1d), run {d['run_id']}: {t['member']} on {t['date']}, "
                  f"\"{t['user']}\"\n",
                  table(["step", "stage", "what happened", "prompt tok", "completion tok"], rows),
                  f"\nTotal: {sum(x['prompt_tok'] + x['completion_tok'] for x in t['steps']):,} tokens.", ""]
    rs = R / "rating_summary.json"
    if rs.exists():
        d = json.load(open(rs))
        parts += [f"## T12 Reply quality (Task 7a): {d['n']} sampled replies, raters {', '.join(d['raters'])}\n",
                  table(["criterion", "mean (1-5)"], [[k, v] for k, v in d["mean"].items()]), "",
                  f"Replies with every criterion >= 4: {d['all_criteria_ge4_pct']}%.", "",
                  table(["category", "mean"], [[k, v] for k, v in d["by_category"].items()]), "",
                  table(["rater pair", "exact", "within 1"],
                        [[k, v["exact"], v["within1"]] for k, v in d["agreement"].items()]), ""]
    out = ROOT / "report" / "tables.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(parts))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
