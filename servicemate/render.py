"""Deterministic wording of tool results (owner: Dev B).

Used by (1) the baseline agent, (2) the offline mock LLM, and (3) the
manager's safety net: when an LLM reply fails the grounding or claims check,
the reply is replaced by this code-generated text, which can only state what
the tools actually returned.
"""
from __future__ import annotations

VERB = {"reserve_book": "reserve", "cancel_reservation": "cancel", "renew_loan": "renew",
        "search_book": "find", "check_availability": "check", "check_fines": "check the fines for",
        "list_loans": "list the loans for", "list_reservations": "list the reservations for",
        "policy_question": "look up the rule for"}


def _target(req: dict) -> str:
    s = req.get("slots", {})
    return (s.get("title") or s.get("book_id") or s.get("reservation_id") or s.get("loan_id")
            or s.get("query") or s.get("author") or s.get("topic") or "that")


def render_obs(tool: str, obs: dict) -> str:
    if not obs.get("ok"):
        return obs.get("message", "That did not work.")
    if tool == "search_catalog":
        if not obs["results"]:
            alt = obs.get("did_you_mean") or []
            return (f"I found no book matching '{obs['query']}'."
                    + (f" Did you mean: {', '.join(alt)}?" if alt else ""))
        items = [f"'{r['title']}' by {r['author']} ({r['book_id']}, "
                 f"{r['available_copies']} free)" for r in obs["results"]]
        return "I found: " + "; ".join(items) + "."
    if tool == "check_availability":
        s = f"'{obs['title']}' has {obs['available_copies']} of {obs['total_copies']} copies free"
        if obs["available_copies"] == 0:
            s += f"; {obs['waiting_list']} member(s) waiting"
            if obs.get("next_due_back"):
                s += f"; next copy due back {obs['next_due_back']}"
        return s + "."
    if tool == "get_my_loans":
        if not obs["loans"]:
            return "You have no books on loan."
        rows = [f"'{l['title']}' ({l['loan_id']}) due {l['due_date']}"
                + (" - OVERDUE" if l["overdue"] else "")
                + f", renewed {l['renewals_used']} of {l['max_renewals']:g} times" for l in obs["loans"]]
        return "Your loans: " + "; ".join(rows) + "."
    if tool == "get_my_reservations":
        if not obs["reservations"]:
            return "You have no active reservations."
        rows = []
        for r in obs["reservations"]:
            tail = f"ready, held until {r['hold_until']}" if r["status"] == "ready" else "waiting"
            rows.append(f"'{r['title']}' ({r['reservation_id']}) at {r['pickup_branch']}, {tail}")
        return "Your reservations: " + "; ".join(rows) + "."
    if tool == "check_fines":
        if obs["total"] == 0:
            return "You have no fines."
        parts = []
        if obs["previous_unpaid"]:
            parts.append(f"Rs {obs['previous_unpaid']:g} unpaid from before")
        for it in obs["overdue_loans"]:
            segs = " + ".join(f"{s['days']} day(s) x Rs {s['rate']:g}" for s in it["rate_segments"])
            parts.append(f"'{it['title']}' overdue {it['days_overdue']} day(s): {segs} = Rs {it['fine']:g}")
        s = f"Your fines total Rs {obs['total']:g} (" + "; ".join(parts) + ")."
        if obs["blocked"]:
            s += (f" This is above the limit of Rs {obs['block_limit']:g}, so borrowing, reserving "
                  "and renewing are blocked until you pay at the desk.")
        return s
    if tool == "get_policy":
        return f"As of {obs['as_of']}: " + "; ".join(obs["rules"]) + "."
    if tool == "reserve_book":
        if obs.get("duplicate"):
            return (f"That reservation was already made ({obs.get('reservation_id')}); "
                    "I did not create a second one.")
        if obs["status"] == "ready":
            tail = f"a copy is ready for pickup at {obs['pickup_branch']} until {obs['hold_until']}"
        else:
            tail = (f"you are number {obs['queue_position']} on the waiting list "
                    f"(pickup at {obs['pickup_branch']})")
        return f"Done - reserved '{obs['title']}' ({obs['reservation_id']}); {tail}."
    if tool == "cancel_reservation":
        if obs.get("duplicate"):
            return f"Reservation {obs['reservation_id']} was already cancelled; nothing more was changed."
        fee = f" A fee of Rs {obs['fee']:g} was added to your account." if obs["fee"] else " No fee was charged."
        return f"Done - cancelled reservation {obs['reservation_id']} for '{obs['title']}'.{fee}"
    if tool == "renew_loan":
        if obs.get("duplicate"):
            return f"'{obs['title']}' was already renewed (due {obs['new_due_date']}); I did not renew it again."
        return f"Done - renewed '{obs['title']}'; the new due date is {obs['new_due_date']}."
    return str(obs)


def summarize_task(outcomes: list[dict]) -> str:
    """outcomes: [{request, status: ok|fail|declined|skipped, tool, obs}]"""
    out = []
    for o in outcomes:
        req, st = o["request"], o["status"]
        verb = VERB.get(req["intent"], req["intent"])
        if st == "ok":
            out.append(render_obs(o["tool"], o["obs"]))
        elif st == "declined":
            out.append(f"Okay, I did not {verb} '{_target(req)}'.")
        elif st == "skipped":
            out.append(f"I did not get to {verb} '{_target(req)}' because an earlier step failed.")
        else:
            msg = (o.get("obs") or {}).get("message", "it did not work")
            out.append(f"I could not {verb} '{_target(req)}': {msg}")
    return " ".join(out) if out else "How else can I help with your library account?"
