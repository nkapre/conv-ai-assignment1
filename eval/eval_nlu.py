"""Task 1b + Task 2: structured-output quality and prompting comparison (owner: Dev B).

Conditions = prompt mode (zero_shot | few_shot) x temperature (0.0 | 0.7) x model.
For each gold utterance we call nlu.understand() exactly as the manager does and score:

  first_try_valid   attempt-1 output parsed AND passed validation (no recovery)
  final_valid       a usable structure was produced (always 1 because of the rule fallback)
  intent_acc        multiset of intents == gold
  slot_f1           micro F1 over (intent, slot, normalised value) triples
  conf_acc / oos_acc / memory_acc   confirmation, out-of-scope, memory-op accuracy
  exact             everything above correct for the utterance
  recovery          counts of none / extracted / reprompt / rules_fallback
  tokens/call, latency

  python -m eval.eval_nlu --models mock groq:llama-3.1-8b-instant ollama:qwen2.5:3b
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from servicemate import nlu
from servicemate.config import ROOT, Settings
from servicemate.llm.base import make_llm
from servicemate.logger import EventLog

from .harness import new_run_id

GOLD = ROOT / "data" / "nlu_gold.json"


def _norm(v) -> str:
    return " ".join(str(v).lower().replace(".", " ").split())


def _triples(reqs) -> set:
    out = set()
    for r in reqs:
        for k, v in (r.get("slots") or {}).items():
            if v not in (None, "", []):
                out.add((r["intent"], k, _norm(v)))
    return out


def score(pred: dict, gold: dict) -> dict:
    p_int = sorted(r["intent"] for r in pred.get("requests", []))
    g_int = sorted(r["intent"] for r in gold["requests"])
    pt, gt = _triples(pred.get("requests", [])), _triples(gold["requests"])
    pm, gm = pred.get("memory") or {}, gold["memory"]
    mem_ok = (sorted((m["key"], _norm(m["value"])) for m in pm.get("remember", []))
              == sorted((m["key"], _norm(m["value"])) for m in gm["remember"])
              and sorted(pm.get("forget", [])) == sorted(gm["forget"])
              and bool(pm.get("recall")) == gm["recall"])
    s = {"intent": p_int == g_int, "tp": len(pt & gt), "fp": len(pt - gt), "fn": len(gt - pt),
         "conf": pred.get("confirmation") == gold["confirmation"],
         "oos": bool(pred.get("out_of_scope")) == gold["out_of_scope"], "memory": mem_ok}
    s["exact"] = s["intent"] and not s["fp"] and not s["fn"] and s["conf"] and s["oos"] and s["memory"]
    return s


def evaluate(model: str, mode: str, temperature: float, items: list, log, settings) -> dict:
    llm = make_llm(model, log, None)          # no cache: every utterance is a real call
    rows, rec, lat = [], Counter(), 0.0
    for it in items:
        log.set_context(case_id=it["id"])
        t0 = time.perf_counter()
        u = nlu.understand(it["text"], llm=llm, settings=settings, log=log, session_date="2026-11-25",
                           mode=mode, temperature=temperature)
        lat += time.perf_counter() - t0
        rec[u.recovery] += 1
        s = score(u.data, it["gold"])
        s.update(id=it["id"], hard=it["hard"], recovery=u.recovery, llm_calls=u.llm_calls)
        rows.append(s)

    def agg(rs):
        tp, fp, fn = (sum(r[k] for r in rs) for k in ("tp", "fp", "fn"))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        n = max(1, len(rs))
        return {"n": len(rs), "first_try_valid": round(sum(r["recovery"] == "none" for r in rs) / n, 3),
                "intent_acc": round(sum(r["intent"] for r in rs) / n, 3), "slot_f1": round(f1, 3),
                "conf_acc": round(sum(r["conf"] for r in rs) / n, 3),
                "oos_acc": round(sum(r["oos"] for r in rs) / n, 3),
                "memory_acc": round(sum(r["memory"] for r in rs) / n, 3),
                "exact": round(sum(r["exact"] for r in rs) / n, 3)}
    return {"model": model, "mode": mode, "temperature": temperature, "all": agg(rows),
            "hard": agg([r for r in rows if r["hard"]]), "recovery": dict(rec),
            "llm_calls": sum(r["llm_calls"] for r in rows),
            "latency_s_per_item": round(lat / max(1, len(items)), 3),
            "errors": [r["id"] for r in rows if not r["exact"]]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mock"])
    ap.add_argument("--modes", nargs="+", default=["zero_shot", "few_shot"])
    ap.add_argument("--temperatures", nargs="+", type=float, default=[0.0, 0.7])
    a = ap.parse_args(argv)
    s = Settings.from_env()
    run_id = new_run_id("nlu")
    log = EventLog(s.log_path, run_id=run_id)
    log.run_header(s, argv)
    items = json.loads(GOLD.read_text())["items"]
    out = []
    for model in a.models:
        for mode in a.modes:
            for temp in a.temperatures:
                with log.tap() as tap:
                    r = evaluate(model, mode, temp, items, log, s)
                r["tokens"] = sum(e.get("prompt_tokens", 0) + e.get("completion_tokens", 0)
                                  for e in tap if e["event"] == "llm_call")
                out.append(r)
                A, H = r["all"], r["hard"]
                print(f"{model:32} {mode:9} T={temp:<3} valid1={A['first_try_valid']:.2f} "
                      f"intent={A['intent_acc']:.2f} slotF1={A['slot_f1']:.2f} exact={A['exact']:.2f} "
                      f"| hard exact={H['exact']:.2f} | rec={r['recovery']} tok={r['tokens']}")
    p = ROOT / "results" / f"nlu_{run_id}.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps({"run_id": run_id, "results": out}, indent=1))
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
