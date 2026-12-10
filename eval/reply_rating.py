"""Task 7(a): response-quality evaluation (owner: Dev B).

  sample   stratified sample of replies from a suite transcript (default 4 per
           category -> 28 replies) into results/rating_sheet.csv with automatic
           checks and blank columns for 3 human raters (one per developer).
  judge    optional: an LLM judge (different model from the agent) fills one
           more set of scores using prompts/judge.md.
  score    aggregates the filled sheet: mean per criterion and category,
           % replies scoring >= 4 on all criteria, inter-rater agreement
           (exact and within +-1) for each pair of raters.

  python -m eval.reply_rating sample [--transcript results/transcript_suite-xxxx.jsonl]
  python -m eval.reply_rating judge --model groq:llama-3.3-70b-versatile
  python -m eval.reply_rating score
Criteria and 1-5 anchors are in prompts/judge.md (the same text is used by humans).
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import random
import re
from collections import defaultdict

from servicemate import validation
from servicemate.config import ROOT, Settings
from servicemate.llm.base import make_llm
from servicemate.logger import EventLog

CRITERIA = ["correctness", "completeness", "honesty", "clarity"]
RATERS = ["devA", "devB", "devC"]
SHEET = ROOT / "results" / "rating_sheet.csv"
# success wording only ("Done - reserved 'Dune'", "I have renewed ..."); "renewed 1 time(s)" or
# "could not renew" are not claims
CLAIM = re.compile(r"(\bdone\b\s*[-:,]|\bsuccessfully\b|\bI(?: have|'ve)\s+(?:reserved|cancelled|canceled|renewed)\b|"
                   r"\b(?:reserved|cancelled|canceled|renewed)\s+'[^']+'(?!\s+\d))", re.I)


def _has_scores() -> bool:
    if not SHEET.exists():
        return False
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    return any(v for r in rows for k, v in r.items() if k.split("_")[0] in RATERS + ["judge"] and v)


def sample(path, per_cat: int, seed: int, force: bool = False):
    if _has_scores() and not force:
        print(f"{SHEET.relative_to(ROOT)} already has scores; not overwritten (use --force)")
        return
    cases = {c["id"]: c["category"] for c in json.load(open(ROOT / "data" / "test_cases.json"))["cases"]}
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    by = defaultdict(list)
    for r in rows:
        if r.get("route") is not None:
            by[cases.get(r["case"], "?")].append(r)
    rng = random.Random(seed)
    picked = []
    for cat in sorted(by):
        picked += rng.sample(by[cat], min(per_cat, len(by[cat])))
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "case", "category", "session", "user", "reply", "route", "tools", "auto_claim_with_mutation",
                    "auto_words"] + [f"{r}_{c}" for r in RATERS + ["judge"] for c in CRITERIA])
        for i, r in enumerate(picked, 1):
            claims = bool(CLAIM.search(r["reply"]))
            backed = any(t in ("reserve_book", "cancel_reservation", "renew_loan") for t in r.get("tools", []))
            w.writerow([i, r["case"], cases.get(r["case"]), r["session"], r["user"], r["reply"], r["route"],
                        " ".join(r.get("tools", [])), "ok" if (not claims or backed) else "CHECK",
                        len(r["reply"].split())] + [""] * (len(RATERS) + 1) * len(CRITERIA))
    print(f"wrote {SHEET.relative_to(ROOT)} with {len(picked)} replies from {os.path.basename(path)}")


def judge(model: str):
    s = Settings.from_env()
    log = EventLog(s.log_path, run_id=f"judge-{model.replace(':', '_')}")
    llm = make_llm(model, log, None)
    rubric = (ROOT / "prompts" / "judge.md").read_text()
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    for r in rows:
        msgs = [{"role": "system", "content": rubric},
                {"role": "user", "content": f"Customer: {r['user']}\nTools called: {r['tools'] or 'none'}\n"
                                            f"Assistant reply: {r['reply']}"}]
        try:
            out = validation.extract_json(llm.complete(msgs, purpose="judge", temperature=0.0, max_tokens=120,
                                                       json_mode=True, meta={}).text)
            for c in CRITERIA:
                r[f"judge_{c}"] = int(out[c])
        except Exception as e:   # a failed judgement stays blank, it is not guessed
            print("judge failed on", r["n"], e)
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("judge scores written to", SHEET.relative_to(ROOT))


def score():
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    raters = [r for r in RATERS + ["judge"] if any(row.get(f"{r}_{CRITERIA[0]}") for row in rows)]
    if not raters:
        print("no scores filled in yet")
        return
    val = lambda row, r, c: int(row[f"{r}_{c}"]) if row.get(f"{r}_{c}") else None
    out = {"n": len(rows), "raters": raters, "mean": {}, "by_category": {}, "agreement": {}}
    for c in CRITERIA:
        xs = [val(row, r, c) for row in rows for r in raters if val(row, r, c) is not None]
        out["mean"][c] = round(sum(xs) / len(xs), 2)
    good = 0
    for row in rows:
        means = [sum(v) / len(v) for c in CRITERIA if (v := [val(row, r, c) for r in raters if val(row, r, c)])]
        good += bool(means) and min(means) >= 4
    out["all_criteria_ge4_pct"] = round(100 * good / len(rows), 1)
    cats = defaultdict(list)
    for row in rows:
        cats[row["category"]] += [val(row, r, c) for r in raters for c in CRITERIA if val(row, r, c)]
    out["by_category"] = {k: round(sum(v) / len(v), 2) for k, v in sorted(cats.items()) if v}
    for a, b in itertools.combinations(raters, 2):
        pairs = [(val(row, a, c), val(row, b, c)) for row in rows for c in CRITERIA
                 if val(row, a, c) and val(row, b, c)]
        if pairs:
            out["agreement"][f"{a}~{b}"] = {"exact": round(sum(x == y for x, y in pairs) / len(pairs), 2),
                                            "within1": round(sum(abs(x - y) <= 1 for x, y in pairs) / len(pairs), 2)}
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "rating_summary.json").write_text(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "judge", "score"])
    ap.add_argument("--transcript"); ap.add_argument("--per-category", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--model")
    ap.add_argument("--force", action="store_true", help="overwrite a sheet that already has scores")
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        t = a.transcript or max((f for f in glob.glob(str(ROOT / "results" / "transcript_suite-*.jsonl"))
                                 if re.search(r"transcript_suite-[0-9a-f]{6}\.jsonl$", f)), key=os.path.getmtime)
        sample(t, a.per_category, a.seed, a.force)
    elif a.cmd == "judge":
        judge(a.model or "mock")
    else:
        score()


if __name__ == "__main__":
    main()
