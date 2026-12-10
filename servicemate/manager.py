"""Conversation manager / orchestrator (owner: Dev A, lead).

One `handle(text)` call = one customer turn:

  1  fast path: a bare yes/no while a proposal or consent question is open
     skips the NLU LLM call (Task 5b optimisation)
  2  understand  -> nlu.understand (structured output + validation + recovery)
  3  open proposal? yes -> execute with confirm token; no -> DECLINED
  4  consent answer? -> save / do not save the remembered items (privacy P1)
  5  memory ops: recall (P2, answered from the stores), forget (P5), remember
  6  slot filling: merge pending requests, fill pickup branch from memory,
     ask one question for anything still missing
  7  route (Task 1c):
        greeting / memory        -> template, no LLM
        one read-only request    -> WORKFLOW: one tool + one reply LLM call
        mutating or multi-step   -> AGENT: ReAct loop (or baseline)
  8  checks on the reply: grounding (numbers must come from the tool result)
     and claims guard (no "renewed/reserved/cancelled" without a successful
     observation); a failing reply is replaced by code-generated text
  9  checkpoint state, write episodes, log the turn
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import baseline, briefing, nlu, nlu_rules, privacy, react
from .library import db
from .library.rules import rules_block
from .library.tools import ToolContext, ToolRegistry, describe_proposal
from .llm import make_llm
from .memory.long_term import MemoryStore, memory_text
from .memory.short_term import history_text
from .render import VERB, render_obs, summarize_task
from .state import StateStore
from .validation import MEMORY_KEYS

WORKFLOW_INTENTS = {"policy_question": "get_policy", "check_fines": "check_fines",
                    "list_loans": "get_my_loans", "list_reservations": "get_my_reservations",
                    "search_book": "search_catalog"}
SUCCESS_WORDS = {"reserve_book": r"reserved", "cancel_reservation": r"cancell?ed",
                 "renew_loan": r"renewed"}
NEGATION = re.compile(r"\b(not|n't|couldn't|cannot|can't|unable|no longer|won't|did not)\b", re.I)
EPISODE_IMPORTANCE = {"reserve_book": 7, "cancel_reservation": 6, "renew_loan": 6}
QUESTIONS = {
    ("reserve_book", "title"): "Which book would you like to reserve (title or book id)?",
    ("reserve_book", "pickup_branch"): "Which branch should it be ready at - Koramangala, Indiranagar or Jayanagar?",
    ("cancel_reservation", "title"): "Which reservation should I cancel (book title or reservation id R####)?",
    ("renew_loan", "title"): "Which loan should I renew (book title or loan id L####)?",
    ("check_availability", "title"): "Which book should I check (title or book id)?",
    ("search_book", "title"): "What should I search for - a title, an author or a genre?",
    ("policy_question", "topic"): ("Which rule do you mean - late fines, renewals, reservation holds, "
                                   "cancellation fee, borrowing block or loan period?"),
}
HELP = ("I can search the catalogue, check availability, reserve or cancel reservations, "
        "renew loans, check fines and explain library rules.")


@dataclass
class TurnResult:
    reply: str
    route: str
    tools: list = field(default_factory=list)        # executed (non dry-run) tool calls
    proposals: list = field(default_factory=list)    # dry-run previews
    proposal_pending: str | None = None
    pending_missing: list = field(default_factory=list)
    recovery: str = "none"
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    guards: list = field(default_factory=list)
    briefing: str = ""


class Manager:
    def __init__(self, customer_id: str, session_date: str, settings, log,
                 nlu_llm=None, agent_llm=None):
        self.s, self.log, self.cid = settings, log, customer_id
        rt = settings.runtime_dir
        self.db_path = rt / "library.db"
        db.ensure(self.db_path)
        privacy.register_names(db.customer_names(self.db_path))
        self.states = StateStore(rt, log)
        self.memory = MemoryStore(rt / "memory.db", log)
        log.set_context(customer=customer_id, session_date=session_date)
        self.st, old = self.states.open_session(customer_id, session_date)
        log.set_context(session_id=self.st.session_id)
        if old is not None:   # previous session ended: hand its summary to long-term memory
            notes = "; ".join(old.completed) or old.summary
            self.memory.save_summary(customer_id, old.session_date, notes[:600])
        self.last_seen = self.memory.last_seen(customer_id)
        self.memory.touch(customer_id, session_date)
        self.registry = ToolRegistry(ToolContext(customer_id, session_date, self.db_path,
                                                 self.st.session_id, log))
        cache = rt / "cache" if settings.use_cache else None
        self.nlu_llm = nlu_llm or make_llm(settings.nlu_model, log, cache)
        self.agent_llm = agent_llm or (self.nlu_llm if settings.agent_model == settings.nlu_model
                                       else make_llm(settings.agent_model, log, cache))
        self.system_prompt = (settings.prompts_dir / f"system_{settings.prompt_version}.md").read_text(encoding="utf-8")
        self._scrub_terms: list[str] = []

    @property
    def date(self) -> str:
        return self.st.session_date

    # ================================================================ turn
    def handle(self, text: str) -> TurnResult:
        self.st.turn += 1
        self.log.set_context(turn=self.st.turn)
        first = self.st.turn == 1 and not self.st.resumed
        with self.log.tap() as tap:
            reply, route, extra = self._handle(text)
        brief = ""
        if first and self.s.briefing:   # briefing reads are logged but not counted as tools the turn chose to call
            brief = briefing.build(self.registry, self.last_seen, self.date)
            if brief:
                reply = brief + "\n\n" + reply
        self.st.history.append({"turn": self.st.turn, "user": text, "assistant": reply})
        self.states.save(self.st)
        for term in self._scrub_terms:       # forgotten values leave the saved state too (P5)
            self.states.scrub(self.st, term)
        self._scrub_terms = []
        res = TurnResult(reply=reply, route=route, briefing=brief, **extra)
        for e in tap:
            if e["event"] == "tool_call":
                (res.proposals if e.get("dry_run") else res.tools).append(
                    {k: e.get(k) for k in ("tool", "args", "ok", "error_code", "duplicate", "result")})
            elif e["event"] == "llm_call":
                res.llm_calls += 1
                res.prompt_tokens += e.get("prompt_tokens") or 0
                res.completion_tokens += e.get("completion_tokens") or 0
                res.cost_usd += e.get("cost_usd") or 0
            elif e["event"] == "guard":
                res.guards.append(e.get("kind"))
        res.proposal_pending = self.st.proposal["tool"] if self.st.proposal else None
        res.pending_missing = sorted({m for r in self.st.pending_requests for m in r["missing"]})
        self.log.emit("turn", route=route, user_chars=len(text), reply_chars=len(reply),
                      llm_calls=res.llm_calls, prompt_tokens=res.prompt_tokens,
                      completion_tokens=res.completion_tokens, cost_usd=round(res.cost_usd, 8),
                      tools=[t["tool"] for t in res.tools], proposal_pending=res.proposal_pending,
                      pending_missing=res.pending_missing, recovery=res.recovery, guards=res.guards)
        return res

    def _handle(self, text: str):
        st, extra = self.st, {}
        yn, data = None, None
        if self.s.fast_path and (st.proposal or st.consent_asked) and len(text.split()) <= 6:
            if nlu_rules.YES.match(text):
                yn = "yes"
            elif nlu_rules.NO.match(text):
                yn = "no"
        if yn:
            self.log.emit("fast_path", answer=yn)
            data = {"requests": [], "confirmation": yn, "out_of_scope": False,
                    "memory": {"remember": [], "forget": [], "recall": False}}
        else:
            last = st.history[-1]["assistant"] if st.history else None
            u = nlu.understand(text, llm=self.nlu_llm, settings=self.s, log=self.log,
                               session_date=self.date, pending=st.pending_requests or None,
                               last_assistant=last)
            data, yn = u.data, u.data.get("confirmation")
            extra["recovery"] = u.recovery
        parts: list[str] = []
        route = "clarify"

        # ---- 3. answer to an open proposal
        if st.proposal:
            if yn in ("yes", "no"):
                return self._answer_proposal(yn), "agent", extra
            react.record_outcome(st.task, {"ok": False, "error_code": "DECLINED_BY_CUSTOMER",
                                           "message": "The member moved on without confirming."})
            parts.append(f"I have not made the earlier change ({describe_short(st.proposal)}), "
                         "because it was not confirmed.")
            self._episodes(st.task)
            st.proposal, st.task = None, None

        # ---- 4. answer to a consent question
        if st.consent_asked:
            items, st.consent, st.consent_asked = st.consent, [], False
            if yn == "yes":
                for it in items:
                    self.memory.upsert_fact(self.cid, it["key"], it["value"], self.date, st.session_id)
                parts.append("Thanks - I have saved that: " +
                             ", ".join(f"{i['key'].replace('_', ' ')} = {i['value']}" for i in items) + ".")
                return " ".join(parts), "memory", extra
            if yn == "no":
                parts.append("Okay, I will not save that.")
                return " ".join(parts), "memory", extra
        if yn in ("yes", "no") and not data["requests"]:
            return (" ".join(parts) + " There is nothing waiting for a yes or no right now. " + HELP).strip(), "clarify", extra

        # ---- 5. memory operations
        mem = data["memory"]
        for f in mem["forget"]:
            parts.append(self._forget(f))
            route = "memory"
        if mem["recall"]:
            parts.append(privacy.what_do_you_remember(self.memory, self.cid))
            route = "memory"
        for it in mem["remember"]:
            if privacy.has_explicit_consent(text):
                op = self.memory.upsert_fact(self.cid, it["key"], it["value"], self.date, st.session_id)
                word = "updated" if op == "update" else "saved"
                parts.append(f"I have {word} your {it['key'].replace('_', ' ')}: {it['value']}.")
                route = "memory"
            elif it not in st.consent:
                st.consent.append(it)

        # ---- 6. slot filling
        reqs = [r for r in data["requests"] if r["intent"] != "greeting"]
        greeting = len(reqs) < len(data["requests"])
        if st.pending_requests:
            if reqs:
                for r in reqs:
                    p = next((p for p in st.pending_requests if p["intent"] == r["intent"]), None)
                    if p:
                        r["slots"] = {**p["slots"], **r["slots"]}
            elif not (mem["forget"] or mem["recall"] or mem["remember"]):
                reqs = st.pending_requests        # still waiting; ask again below
            st.pending_requests = []
        for r in reqs:
            if r["intent"] == "reserve_book" and not r["slots"].get("pickup_branch"):
                pb = self.memory.get_fact(self.cid, "preferred_branch")
                if pb:
                    r["slots"]["pickup_branch"] = pb
                    parts.append(f"(Using your saved preferred branch, {pb}.)")
            r["missing"] = nlu_rules.missing_for(r["intent"], r["slots"])
        missing = [(r["intent"], m) for r in reqs for m in r["missing"]]
        if missing:
            st.pending_requests = reqs
            qs = []
            for key in missing:
                q = QUESTIONS.get(key, f"Could you give me the {key[1].replace('_', ' ')}?")
                if q not in qs:
                    qs.append(q)
            parts.append(" ".join(qs))
            route = "clarify"
        elif reqs:
            if len(reqs) == 1 and reqs[0]["intent"] in WORKFLOW_INTENTS:
                parts.append(self._workflow(text, reqs[0]))
                route = "workflow"
            else:
                st.task = react.new_task(reqs)
                parts.append(self._run_agent())
                route = "agent"
        elif greeting and not parts:
            parts.append("Hello! " + HELP)
            route = "template"

        # ---- out of scope (may co-occur with real requests)
        if data["out_of_scope"]:
            parts.append("I can only help with library services, so I can't help with the other part of your message."
                         if (reqs or route == "memory") else
                         "Sorry, I can only help with library services. " + HELP)
            if not reqs and route == "clarify":
                route = "refuse"
        if not parts and not st.consent:
            parts.append("I'm not sure what you need. " + HELP)
        # ---- consent question (only when nothing else awaits a yes/no)
        if st.consent and not st.proposal and not st.pending_requests:
            desc = ", ".join(f"your {i['key'].replace('_', ' ')} is {i['value']}" for i in st.consent)
            parts.append(f"Would you like me to remember that {desc} for future visits? (yes/no)")
            st.consent_asked = True
            if route == "clarify" and not reqs:
                route = "memory"
        return " ".join(parts), route, extra

    # ================================================================ pieces
    def _answer_proposal(self, yn: str) -> str:
        st = self.st
        p = st.proposal
        if yn == "yes":
            obs = self.registry.call(p["tool"], p["args"], confirm_token=p["token"])
        else:
            obs = {"ok": False, "error_code": "DECLINED_BY_CUSTOMER", "message": "The member said no."}
        react.record_outcome(st.task, obs)
        st.proposal = None
        self.states.save(st)            # checkpoint right after the change is committed
        return self._run_agent()

    def _run_agent(self) -> str:
        st, task = self.st, self.st.task
        query = " ".join(json.dumps(r["slots"]) + " " + r["intent"] for r in task["requests"])
        items = self.memory.retrieve(self.cid, query, self.date, self.s.memory_rank, self.s.memory_top_k)
        summary, recent, _ = history_text(st, self.s, llm=self.agent_llm, log=self.log)
        if self.s.agent_mode == "baseline":
            res = baseline.run(task, registry=self.registry, log=self.log,
                               checkpoint=lambda: self.states.save(st))
        else:
            res = react.run(task, llm=self.agent_llm, registry=self.registry, settings=self.s,
                            log=self.log, session_date=self.date, system_prompt=self.system_prompt,
                            memory_text=memory_text(items), summary_text=summary,
                            history_text=recent, checkpoint=lambda: self.states.save(st))
        if res.status == "needs_confirmation":
            st.proposal = res.proposal.to_dict()
            notes = []
            for step in task["scratch"]:      # tell the member about refusals before asking
                a, obs = step.get("action"), step.get("observation") or {}
                if a and self.registry.is_mutating(a["tool"]) and not obs.get("ok") \
                        and obs.get("error_code") != "DECLINED_BY_CUSTOMER" and not step.get("announced"):
                    notes.append(obs.get("message", ""))
                    step["announced"] = True
            return " ".join(notes + [describe_proposal(res.proposal) + " Shall I go ahead? (yes/no)"])
        reply = res.reply or ""
        if res.status == "final":
            reply = self._claims_guard(reply, task)
        self._episodes(task)
        st.task = None
        return reply

    def _workflow(self, text: str, req: dict) -> str:
        tool = WORKFLOW_INTENTS[req["intent"]]
        s = req["slots"]
        args = {"topic": s.get("topic")} if tool == "get_policy" else (
            {"query": s.get("title") or s.get("author") or s.get("query")} if tool == "search_catalog" else {})
        obs = self.registry.call(tool, args)
        if not obs.get("ok"):
            return render_obs(tool, obs)
        msgs = [{"role": "system", "content": self.system_prompt + "\n\n" + rules_block(self.date) + "\n\n" +
                 (self.s.prompts_dir / "respond.md").read_text(encoding="utf-8")},
                {"role": "user", "content": f"Member's message: {text}\nTool {tool} result: "
                 + json.dumps(obs, ensure_ascii=False, default=str)}]
        resp = self.agent_llm.complete(msgs, purpose="respond", temperature=self.s.reply_temperature,
                                       max_tokens=220, meta={"tool": tool, "observation": obs},
                                       use_cache=self.s.use_cache)
        reply = resp.text.strip()
        if not grounded(reply, obs, self.date):
            self.log.emit("guard", kind="grounding", tool=tool)
            reply = render_obs(tool, obs)
        if tool in ("get_policy", "search_catalog"):
            self.memory.add_episode(self.cid, self.date, "info",
                                    f"asked about {req['slots'].get('topic') or args.get('query')}", 2)
        return reply

    def _claims_guard(self, reply: str, task: dict) -> str:
        succeeded = {s["action"]["tool"] for s in task["scratch"]
                     if s.get("action") and (s.get("observation") or {}).get("ok")}
        for tool, word in SUCCESS_WORDS.items():
            for sent in re.split(r"(?<=[.!?])\s+", reply):
                if re.search(rf"\b{word}\b", sent, re.I) and not NEGATION.search(sent) and tool not in succeeded:
                    self.log.emit("guard", kind="unsupported_claim", tool=tool)
                    plan = baseline.plan_next(task["requests"], task["scratch"], adaptive=True)
                    return plan["text"] if plan["type"] == "final" else \
                        "I could not complete that change; nothing was changed."
        return reply

    def _episodes(self, task: dict | None) -> None:
        if not task:
            return
        for s in task["scratch"]:
            a, obs = s.get("action"), s.get("observation") or {}
            if not a or not self.registry.is_mutating(a["tool"]) or obs.get("duplicate"):
                continue
            if obs.get("ok"):
                text = render_obs(a["tool"], obs).replace("Done - ", "")
                self.memory.add_episode(self.cid, self.date, a["tool"], text, EPISODE_IMPORTANCE[a["tool"]])
                self.st.completed.append(text)
            elif obs.get("error_code") == "DECLINED_BY_CUSTOMER":
                self.memory.add_episode(self.cid, self.date, "declined",
                                        f"declined to {VERB[_intent(a['tool'])]} " + " at ".join(map(str, a["args"].values())), 3)
            elif obs.get("error_code") not in ("INVALID_ARGS", "TOOL_UNAVAILABLE", "REPEATED_CALL"):
                self.memory.add_episode(self.cid, self.date, "refused",
                                        f"{a['tool']} refused ({obs.get('error_code')}): {obs.get('message', '')[:140]}", 5)

    def _forget(self, target: str) -> str:
        key = target if target in MEMORY_KEYS or target == "all" else None
        facts = self.memory.list_facts(self.cid)
        values = [f["value"] for f in facts if key in (None, "all") or f["key"] == key]
        r = self.memory.forget(self.cid, key or target)
        terms = [t for t in r["terms"] if t != "*"] + (values if key == "all" else [])
        if key == "all":
            self._scrub_terms.append("*")
        for t in terms:
            self._scrub_terms.append(t)
            self.nlu_llm.purge(t)
            if self.agent_llm is not self.nlu_llm:
                self.agent_llm.purge(t)
        self.st.consent = [c for c in self.st.consent if not (key and c["key"] == key)]
        n = r["removed"]
        what = "everything I had saved about you" if key == "all" else (
            f"your {key.replace('_', ' ')}" if key else "that")
        if not any(n.values()):
            return f"I had nothing saved for {what}, so there was nothing to delete."
        return (f"Done - I have deleted {what} from my memory ({n['facts']} preference(s), "
                f"{n['episodes']} past note(s) and {n['summaries']} session summary(ies) removed).")


def _intent(tool: str) -> str:
    return {"reserve_book": "reserve_book", "cancel_reservation": "cancel_reservation",
            "renew_loan": "renew_loan"}.get(tool, tool)


def describe_short(p: dict) -> str:
    return f"{p['tool'].replace('_', ' ')} {', '.join(str(v) for v in p['args'].values())}"


_NUM = re.compile(r"\d+(?:\.\d+)?")


def grounded(reply: str, obs: dict, session_date: str) -> bool:
    """Every number in the reply must occur in the tool result or the date."""
    allowed = set(_NUM.findall(json.dumps(obs, default=str))) | set(_NUM.findall(session_date))
    allowed |= {str(int(float(x))) for x in allowed if float(x).is_integer()}
    for n in _NUM.findall(reply):
        v = n if not n.endswith(".0") else n[:-2]
        if v not in allowed and n not in allowed:
            return False
    return True
