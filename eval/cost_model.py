"""Task 5b/5c: cost and token estimate from logged calls (owner: Dev B).

Reads the llm_call / turn events of one suite run from the event log and
projects cost per turn and per month for every priced model, plus the
"split" design (small model for NLU, larger model for the agent).

Token counts are the provider's reported usage when a real model was used
(usage_source=provider) and local estimates otherwise. Prices are USD per
million tokens from config.PRICING_USD_PER_MTOK; CHECK THEM on the provider
pricing pages on the day you submit and note the date in the report.

  python -m eval.cost_model                    # latest suite run
  python -m eval.cost_model --run suite-ab12cd --compare suite-ef34gh   # e.g. cache+fast path off vs on
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from servicemate.config import PRICING_USD_PER_MTOK, ROOT, USD_TO_INR, Settings

NLU_PURPOSES = {"nlu", "nlu_repair"}


def usage(run_id: str, log_path) -> dict:
    by = defaultdict(lambda: {"calls": 0, "prompt": 0, "completion": 0, "cached": 0})
    turns = fast = 0
    sources = set()
    for line in open(log_path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("run_id") != run_id:
            continue
        if e["event"] == "llm_call":
            b = by[e.get("purpose", "?")]
            b["calls"] += 1
            if e.get("cached"):
                b["cached"] += 1
                continue
            b["prompt"] += e.get("prompt_tokens", 0)
            b["completion"] += e.get("completion_tokens", 0)
            sources.add(e.get("usage_source"))
        elif e["event"] == "turn":
            turns += 1
            fast += e.get("llm_calls", 0) == 0
    return {"run_id": run_id, "turns": turns, "zero_llm_turns": fast, "by_purpose": dict(by),
            "usage_source": sorted(s for s in sources if s)}


def cost_per_turn(u: dict, nlu_model: str, agent_model: str) -> float:
    total = 0.0
    for purpose, b in u["by_purpose"].items():
        pin, pout = PRICING_USD_PER_MTOK.get(nlu_model if purpose in NLU_PURPOSES else agent_model, (0, 0))
        total += (b["prompt"] * pin + b["completion"] * pout) / 1e6
    return total / max(1, u["turns"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run"); ap.add_argument("--compare")
    ap.add_argument("--turns-per-conversation", type=float, default=4.0)
    ap.add_argument("--volumes", nargs="+", type=int, default=[1_000, 10_000, 100_000])
    a = ap.parse_args(argv)
    s = Settings.from_env()
    run = a.run
    if not run:
        latest = max(glob.glob(str(ROOT / "results" / "suite_suite-*.json")), key=os.path.getmtime)
        run = json.load(open(latest))["run_id"]
    u = usage(run, s.log_path)
    print(f"run {run}: {u['turns']} turns, {u['zero_llm_turns']} with no LLM call, usage={u['usage_source']}")
    print(f"{'purpose':12} {'calls':>6} {'cached':>6} {'prompt tok':>10} {'compl tok':>9} {'tok/turn':>8}")
    for p, b in sorted(u["by_purpose"].items()):
        print(f"{p:12} {b['calls']:6} {b['cached']:6} {b['prompt']:10} {b['completion']:9} "
              f"{(b['prompt'] + b['completion']) / max(1, u['turns']):8.0f}")
    priced = [m for m in PRICING_USD_PER_MTOK if "*" not in m and m != "mock"]
    designs = [(m, m) for m in priced] + [("groq:llama-3.1-8b-instant", "groq:llama-3.3-70b-versatile"),
                                         ("groq:llama-3.1-8b-instant", "openai:gpt-4o-mini")]
    rows = []
    print(f"\n{'NLU model':30} {'agent model':30} {'USD/turn':>10} " +
          " ".join(f"{'INR/mo@' + format(v, ','):>14}" for v in a.volumes))
    for nm, am in designs:
        c = cost_per_turn(u, nm, am)
        month = {v: c * a.turns_per_conversation * v for v in a.volumes}
        rows.append({"nlu_model": nm, "agent_model": am, "usd_per_turn": c,
                     "usd_per_month": month, "inr_per_month": {v: x * USD_TO_INR for v, x in month.items()}})
        print(f"{nm:30} {am:30} {c:10.6f} " + " ".join(f"{month[v] * USD_TO_INR:14,.0f}" for v in a.volumes))
    out = {"run": u, "turns_per_conversation": a.turns_per_conversation, "designs": rows,
           "prices_usd_per_mtok": PRICING_USD_PER_MTOK, "usd_to_inr": USD_TO_INR}
    if a.compare:
        v = usage(a.compare, s.log_path)
        tok = lambda x: sum(b["prompt"] + b["completion"] for b in x["by_purpose"].values()) / max(1, x["turns"])
        out["compare"] = {"run": v, "tokens_per_turn": tok(v), "this_tokens_per_turn": tok(u)}
        print(f"\ntokens/turn: {run} = {tok(u):.0f} vs {a.compare} = {tok(v):.0f} "
              f"({100 * (1 - tok(u) / max(1, tok(v))):.1f}% saved)")
    p = ROOT / "results" / f"cost_{run}.json"
    p.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
