"""Baseline agent: router + fixed tool chains, no LLM between steps (owner: Dev A, lead).

Task 3(c) compares the ReAct loop (react.py) against this baseline.

`plan_next(requests, scratch, adaptive)` is a deterministic planner that
reads the observations gathered so far and returns the next tool call or the
final outcomes. With adaptive=False it is the *baseline*: one fixed chain per
intent (search -> take top hit -> act), no use of `did_you_mean` hints, and
the chain aborts the remaining requests after the first failure. With
adaptive=True it is the policy the offline MockLLM follows inside the ReAct
loop (it re-searches with suggestions and continues past a failed request).
Real-LLM ReAct runs do not use this planner at all.
"""
from __future__ import annotations

from .render import summarize_task

READ_FOR_TITLE = {"renew_loan": ("get_my_loans", "loans", "loan_id"),
                  "cancel_reservation": ("get_my_reservations", "reservations", "reservation_id")}
SIMPLE = {"check_fines": ("check_fines", {}), "list_loans": ("get_my_loans", {}),
          "list_reservations": ("get_my_reservations", {})}


def _find(scratch: list, tool: str, args: dict):
    for s in reversed(scratch):
        a = s.get("action") or {}
        if a.get("tool") == tool and a.get("args") == args:
            return s.get("observation")
    return None


def _act(tool, args, thought):
    return {"type": "act", "tool": tool, "args": args, "thought": thought}


def _resolve_book(slots: dict, scratch: list, adaptive: bool):
    if slots.get("book_id"):
        return "id", slots["book_id"]
    q = slots.get("title")
    if not q:
        return "fail", {"ok": False, "error_code": "MISSING_TITLE", "message": "no title given"}
    obs = _find(scratch, "search_catalog", {"query": q})
    if obs is None:
        return "act", _act("search_catalog", {"query": q}, f"I need the book id for '{q}'.")
    if not obs.get("ok"):
        return "fail", obs
    res = obs["results"]
    exact = [r for r in res if r["title"].lower() == q.lower()]
    if exact or res:
        return "id", (exact or res)[0]["book_id"]
    if adaptive and obs.get("did_you_mean"):
        q2 = obs["did_you_mean"][0]
        obs2 = _find(scratch, "search_catalog", {"query": q2})
        if obs2 is None:
            return "act", _act("search_catalog", {"query": q2},
                               f"No exact match for '{q}'; the catalogue suggests '{q2}', so I search that.")
        if obs2.get("ok") and obs2["results"]:
            return "id", obs2["results"][0]["book_id"]
    return "fail", {"ok": False, "error_code": "NO_MATCH",
                    "message": f"I found no book matching '{q}' in the catalogue."}


def _resolve_owned(intent: str, slots: dict, scratch: list):
    tool, key, idk = READ_FOR_TITLE[intent]
    if slots.get(idk):
        return "id", slots[idk]
    obs = _find(scratch, tool, {})
    if obs is None:
        return "act", _act(tool, {}, f"I need the {idk} for '{slots.get('title')}'.")
    if not obs.get("ok"):
        return "fail", obs
    t = (slots.get("title") or "").lower()
    hits = [x for x in obs[key] if t and (t in x["title"].lower() or x["title"].lower() in t)]
    if not hits:
        what = "loan" if intent == "renew_loan" else "active reservation"
        return "fail", {"ok": False, "error_code": "NOT_FOUND_FOR_CUSTOMER",
                        "message": f"you have no {what} for '{slots.get('title')}'."}
    return "id", hits[0][idk]


def _step_for(req: dict, scratch: list, adaptive: bool):
    """Return ('act', action) | ('done', outcome)."""
    intent, slots = req["intent"], req.get("slots", {})
    done = lambda st, tool, obs: ("done", {"request": req, "status": st, "tool": tool, "obs": obs})

    def call(tool, args, thought):
        obs = _find(scratch, tool, args)
        if obs is None:
            return "act", _act(tool, args, thought)
        if obs.get("error_code") == "DECLINED_BY_CUSTOMER":
            return done("declined", tool, obs)
        return done("ok" if obs.get("ok") else "fail", tool, obs)

    if intent in SIMPLE:
        tool, args = SIMPLE[intent]
        return call(tool, args, f"{intent} needs one read: {tool}.")
    if intent == "policy_question":
        return call("get_policy", {"topic": slots.get("topic")}, "Answer from the rule in force today.")
    if intent == "search_book":
        q = slots.get("title") or slots.get("author") or slots.get("query")
        return call("search_catalog", {"query": q}, f"Search the catalogue for '{q}'.")
    if intent in ("check_availability", "reserve_book"):
        kind, val = _resolve_book(slots, scratch, adaptive)
        if kind == "act":
            return "act", val
        if kind == "fail":
            return done("fail", "search_catalog", val)
        if intent == "check_availability":
            return call("check_availability", {"book_id": val}, f"Check copies of {val}.")
        return call("reserve_book", {"book_id": val, "pickup_branch": slots.get("pickup_branch")},
                    f"Reserve {val}; this changes data so it needs confirmation.")
    if intent in READ_FOR_TITLE:
        kind, val = _resolve_owned(intent, slots, scratch)
        if kind == "act":
            return "act", val
        if kind == "fail":
            return done("fail", READ_FOR_TITLE[intent][0], val)
        tool, idk = intent, READ_FOR_TITLE[intent][2]
        return call(tool, {idk: val}, f"{tool} {val}; this changes data so it needs confirmation.")
    return done("ok", None, {"ok": True})


def plan_next(requests: list, scratch: list, adaptive: bool = True) -> dict:
    outcomes = []
    for i, req in enumerate(requests):
        kind, val = _step_for(req, scratch, adaptive)
        if kind == "act":
            return val
        outcomes.append(val)
        if not adaptive and val["status"] == "fail":
            outcomes += [{"request": r, "status": "skipped", "tool": None, "obs": None}
                         for r in requests[i + 1:]]
            break
    return {"type": "final", "outcomes": outcomes, "text": summarize_task(outcomes)}


def run(task: dict, *, registry, log, checkpoint=None, max_steps: int = 8):
    """Same contract as react.run (returns an AgentResult)."""
    from .react import AgentResult
    while task["steps"] < max_steps:
        nxt = plan_next(task["requests"], task["scratch"], adaptive=False)
        if nxt["type"] == "final":
            task["status"] = "done"
            return AgentResult("final", nxt["text"], None, task, outcomes=nxt["outcomes"])
        tool, args = nxt["tool"], nxt["args"]
        if registry.is_mutating(tool):
            prop = registry.propose(tool, args)
            if hasattr(prop, "token"):
                task["pending_action"] = {"tool": tool, "args": args, "thought": nxt["thought"]}
                task["status"] = "awaiting_confirmation"
                return AgentResult("needs_confirmation", None, prop, task)
            obs = prop
        else:
            obs = registry.call(tool, args)
        task["scratch"].append({"step": task["steps"] + 1, "thought": nxt["thought"],
                                "action": {"tool": tool, "args": args}, "observation": obs})
        task["steps"] += 1
        log.emit("react_step", agent="baseline", step=task["steps"], tool=tool,
                 ok=bool(obs.get("ok")), error_code=obs.get("error_code"))
        if checkpoint:
            checkpoint()
    task["status"] = "stopped"
    return AgentResult("stopped", "Sorry, I could not finish that request.", None, task)
