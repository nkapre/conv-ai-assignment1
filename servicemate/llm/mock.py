"""Deterministic offline LLM (owner: Dev B).

Lets every module, unit test and eval script run with no API key and no
network. It is NOT a model under evaluation: report numbers must come from
real providers. Token counts are local estimates (usage_source="estimate").

Dispatch on meta["purpose"]-specific inputs passed by the caller:
  nlu / nlu_repair  -> nlu_rules.parse(user_text), merged with pending slots
  react             -> baseline.plan_next(requests, scratch, adaptive=True)
  respond           -> render.render_obs(tool, observation)
  summarize         -> extractive summary of the given turns

fault_rate > 0 corrupts that fraction of first-attempt NLU outputs (prose
around JSON, unknown intent, truncated JSON), chosen by a hash of the input
so runs are reproducible; this exercises the recovery path in nlu.py.
"""
from __future__ import annotations

import hashlib
import json
import time

from .. import nlu_rules
from ..baseline import plan_next
from ..render import render_obs
from .base import BaseClient, _estimate

FAULTS = ["prose", "bad_intent", "truncated"]


class MockLLM(BaseClient):
    spec = "mock"

    def __init__(self, fault_rate: float = 0.0):
        self.fault_rate = fault_rate

    def complete(self, messages, *, temperature, max_tokens, json_mode, meta):
        t0 = time.perf_counter()
        meta = meta or {}
        if "user_text" in meta:
            text = self._nlu(meta)
        elif "requests" in meta:
            nxt = plan_next(meta["requests"], meta.get("scratch", []), adaptive=True)
            if nxt["type"] == "act":
                text = json.dumps({"thought": nxt["thought"],
                                   "action": {"tool": nxt["tool"], "args": nxt["args"]}})
            else:
                text = json.dumps({"thought": "All requests are handled; I answer from the observations.",
                                   "final_answer": nxt["text"]})
        elif "observation" in meta:
            text = render_obs(meta["tool"], meta["observation"])
        elif "turns" in meta:
            parts = [f"customer: {t['user'][:80]}" for t in meta["turns"] if t.get("user")]
            text = ("Earlier in this session - " + "; ".join(parts))[:600]
        else:
            text = "How can I help with your library account?"
        return _estimate(messages, text, "mock", t0)

    def _nlu(self, meta) -> str:
        user = meta["user_text"]
        out = nlu_rules.parse(user)
        pending = meta.get("pending") or []
        if pending and not out["requests"] and out["confirmation"] is None:
            extra = nlu_rules.extract_slots(user)
            merged = []
            for p in pending:
                slots = {**p.get("slots", {}),
                         **{k: v for k, v in extra.items() if k in nlu_rules.ALLOWED.get(p["intent"], set())}}
                if "title" in nlu_rules.ALLOWED.get(p["intent"], set()) and "title" in p.get("missing", []) \
                        and "title" not in slots and not set(extra) & {"book_id", "reservation_id", "loan_id"}:
                    bare = user.strip().strip(".!?\"'")
                    if 1 <= len(bare.split()) <= 8 and "pickup_branch" not in extra:
                        slots["title"] = bare
                if p["intent"] == "policy_question" and "topic" not in slots:
                    low = user.lower()
                    for word, topic in (("cancel", "cancellation_fee"), ("renew", "renewals"),
                                        ("hold", "reservation_hold"), ("block", "borrowing_block"),
                                        ("period", "loan_period"), ("fine", "late_fine")):
                        if word in low:
                            slots["topic"] = topic
                            break
                merged.append({"intent": p["intent"], "slots": slots,
                               "missing": nlu_rules.missing_for(p["intent"], slots)})
            out["requests"] = merged
        text = json.dumps(out, ensure_ascii=False)
        if meta.get("attempt", 1) == 1 and self.fault_rate > 0:
            h = int(hashlib.sha256(user.encode()).hexdigest()[:8], 16)
            if (h % 1000) / 1000 < self.fault_rate:
                kind = FAULTS[h % len(FAULTS)]
                if kind == "prose":
                    text = "Sure! Here is the JSON you asked for:\n```json\n" + text + "\n```"
                elif kind == "bad_intent" and out["requests"]:
                    out["requests"][0]["intent"] = "book_reservation"
                    text = json.dumps(out)
                else:
                    text = text[: max(5, len(text) // 2)]
        return text
