"""Library tools with input schemas and safety checks (owner: Dev A, lead) — Task 3(a).

Safety properties enforced in code (the LLM cannot bypass them):
  S1  Input validation against each tool's schema (types, patterns, enums,
      no unknown keys). customer_id is never accepted from the model; it is
      injected from the authenticated session (ToolContext).
  S2  Ownership: loans/reservations must belong to the current customer.
  S3  Confirmation: a mutating tool runs only with the confirm token issued by
      `propose()` for exactly the same arguments.
  S4  Idempotency: the result of each mutating call is stored under a key
      (customer, tool, args, session date) in the SAME transaction as the
      change, so a repeated request or a retry after a crash returns the
      original result with duplicate=True instead of changing data twice.
  S5  Business rules use the rule version valid on the session date (rules.py).
  S6  Tools return structured errors (error_code, message, hint) so the ReAct
      loop can adapt instead of repeating the same call.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from . import db, rules


@dataclass
class ToolContext:
    customer_id: str
    session_date: str
    db_path: Path
    session_id: str
    log: object

    @property
    def today(self) -> date:
        return date.fromisoformat(self.session_date)


@dataclass
class ToolSpec:
    name: str
    description: str
    params: dict
    fn: Callable
    mutating: bool = False

    def schema(self) -> dict:
        props, required = {}, []
        for k, p in self.params.items():
            props[k] = {kk: vv for kk, vv in p.items() if kk != "optional"}
            if not p.get("optional"):
                required.append(k)
        return {"name": self.name, "description": self.description, "mutating": self.mutating,
                "parameters": {"type": "object", "properties": props, "required": required,
                               "additionalProperties": False}}


def err(code: str, message: str, hint: str = "") -> dict:
    out = {"ok": False, "error_code": code, "message": message}
    if hint:
        out["hint"] = hint
    return out


# ----------------------------------------------------------------- helpers
def _fines(conn: sqlite3.Connection, ctx: ToolContext) -> dict:
    cust = conn.execute("SELECT outstanding_fine FROM customers WHERE customer_id=?",
                        (ctx.customer_id,)).fetchone()
    items, accrued = [], 0.0
    for ln in conn.execute("""SELECT l.loan_id, l.due_date, b.title FROM loans l JOIN books b
                              USING(book_id) WHERE l.customer_id=? AND l.status='open'""",
                           (ctx.customer_id,)):
        due = date.fromisoformat(ln["due_date"])
        if due < ctx.today:
            amount, segments = rules.fine_between(due + timedelta(days=1), ctx.today)
            accrued += amount
            items.append({"loan_id": ln["loan_id"], "title": ln["title"],
                          "due_date": ln["due_date"], "days_overdue": (ctx.today - due).days,
                          "fine": amount, "rate_segments": segments})
    limit = rules.rule("fine_block_limit", ctx.today)
    total = (cust["outstanding_fine"] or 0) + accrued
    return {"previous_unpaid": cust["outstanding_fine"] or 0, "accrued_overdue": accrued,
            "total": total, "overdue_loans": items, "block_limit": limit.value,
            "block_limit_since": limit.effective_from.isoformat(),
            "blocked": total > limit.value}


def _member_gate(conn, ctx) -> dict | None:
    cust = conn.execute("SELECT status FROM customers WHERE customer_id=?",
                        (ctx.customer_id,)).fetchone()
    if cust is None:
        return err("UNKNOWN_CUSTOMER", "This member account was not found.")
    if cust["status"] != "active":
        return err("ACCOUNT_SUSPENDED", "This membership is suspended, so changes are not allowed.",
                   "Ask the member to contact the front desk.")
    f = _fines(conn, ctx)
    if f["blocked"]:
        return err("BLOCKED_BY_FINES",
                   f"Outstanding fines are Rs {f['total']:g}, above the limit of Rs {f['block_limit']:g} "
                   f"(rule in force since {f['block_limit_since']}).",
                   "Tell the member the fine amount; they can pay at the desk.")
    return None


def _book(conn, book_id):
    return conn.execute("SELECT * FROM books WHERE book_id=?", (book_id,)).fetchone()


def expire_holds(conn, today: str) -> int:
    """Ready holds past hold_until expire and the copy returns to the shelf.
    hold_until was fixed when the hold was created (grandfathered rule version)."""
    rows = conn.execute("SELECT reservation_id, book_id FROM reservations WHERE status='ready' "
                        "AND hold_until < ?", (today,)).fetchall()
    for r in rows:
        conn.execute("UPDATE reservations SET status='expired' WHERE reservation_id=?", (r["reservation_id"],))
        conn.execute("UPDATE books SET available_copies = available_copies + 1 WHERE book_id=?", (r["book_id"],))
    return len(rows)


# ----------------------------------------------------------------- read tools
def search_catalog(conn, ctx, query: str, limit: int = 5) -> dict:
    q = query.lower().strip()
    rows = conn.execute("SELECT * FROM books").fetchall()
    scored = []
    for r in rows:
        hay = f"{r['title']} {r['author']} {r['genre']}".lower()
        if q in hay:
            scored.append((2 if q in r["title"].lower() else 1, r))
        elif all(w in hay for w in q.split()):
            scored.append((1, r))
    scored.sort(key=lambda x: (-x[0], x[1]["title"]))
    results = [{"book_id": r["book_id"], "title": r["title"], "author": r["author"],
                "available_copies": r["available_copies"]} for _, r in scored[:limit]]
    out = {"ok": True, "query": query, "results": results}
    if not results:
        titles = [r["title"] for r in rows]
        close = difflib.get_close_matches(query, titles, n=3, cutoff=0.5)
        out["did_you_mean"] = close
        out["hint"] = "No match. Try a suggested title, the author, or fewer words."
    return out


def check_availability(conn, ctx, book_id: str) -> dict:
    b = _book(conn, book_id)
    if not b:
        return err("BOOK_NOT_FOUND", f"No book with id {book_id}.", "Use search_catalog to find the id.")
    waiting = conn.execute("SELECT COUNT(*) c FROM reservations WHERE book_id=? AND status='waiting'",
                           (book_id,)).fetchone()["c"]
    nxt = conn.execute("SELECT MIN(due_date) d FROM loans WHERE book_id=? AND status='open'",
                       (book_id,)).fetchone()["d"]
    return {"ok": True, "book_id": book_id, "title": b["title"],
            "available_copies": b["available_copies"], "total_copies": b["total_copies"],
            "waiting_list": waiting, "next_due_back": nxt}


def get_my_loans(conn, ctx) -> dict:
    max_ren = rules.rule("max_renewals", ctx.today)
    loans = []
    for r in conn.execute("""SELECT l.*, b.title FROM loans l JOIN books b USING(book_id)
                             WHERE customer_id=? AND status='open' ORDER BY due_date""",
                          (ctx.customer_id,)):
        due = date.fromisoformat(r["due_date"])
        loans.append({"loan_id": r["loan_id"], "book_id": r["book_id"], "title": r["title"],
                      "due_date": r["due_date"], "overdue": due < ctx.today,
                      "renewals_used": r["renewals"], "max_renewals": max_ren.value})
    return {"ok": True, "loans": loans}


def get_my_reservations(conn, ctx) -> dict:
    res = [dict(r) | {"title": r["title"]} for r in conn.execute(
        """SELECT r.reservation_id, r.book_id, b.title, r.pickup_branch, r.status, r.hold_until,
                  r.created_on FROM reservations r JOIN books b USING(book_id)
           WHERE customer_id=? AND status IN ('waiting','ready') ORDER BY created_on""",
        (ctx.customer_id,))]
    return {"ok": True, "reservations": res}


def check_fines(conn, ctx) -> dict:
    return {"ok": True, **_fines(conn, ctx)}


def get_policy(conn, ctx, topic: str) -> dict:
    return rules.policy_text(topic, ctx.today)


# ----------------------------------------------------------------- write tools
def reserve_book(conn, ctx, book_id: str, pickup_branch: str, dry_run: bool = False) -> dict:
    b = _book(conn, book_id)
    if not b:
        return err("BOOK_NOT_FOUND", f"No book with id {book_id}.", "Use search_catalog first.")
    gate = _member_gate(conn, ctx)
    if gate:
        return gate
    if conn.execute("""SELECT 1 FROM reservations WHERE customer_id=? AND book_id=? AND
                       status IN ('waiting','ready')""", (ctx.customer_id, book_id)).fetchone():
        return err("ALREADY_RESERVED", f"You already have an active reservation for '{b['title']}'.")
    if conn.execute("SELECT 1 FROM loans WHERE customer_id=? AND book_id=? AND status='open'",
                    (ctx.customer_id, book_id)).fetchone():
        return err("ALREADY_BORROWED", f"You currently have '{b['title']}' on loan.")
    limit = rules.rule("max_active_reservations", ctx.today)
    active = conn.execute("""SELECT COUNT(*) c FROM reservations WHERE customer_id=? AND
                             status IN ('waiting','ready')""", (ctx.customer_id,)).fetchone()["c"]
    if active >= limit.value:
        return err("RESERVATION_LIMIT", f"You already have {active} active reservations "
                   f"(maximum {limit.value:g}).", "Offer to cancel one first.")
    hold = rules.rule("reservation_hold_days", ctx.today)
    if b["available_copies"] > 0:
        status, hold_until = "ready", (ctx.today + timedelta(days=int(hold.value))).isoformat()
    else:
        status, hold_until = "waiting", None
    queue = conn.execute("SELECT COUNT(*) c FROM reservations WHERE book_id=? AND status='waiting'",
                         (book_id,)).fetchone()["c"] + (1 if status == "waiting" else 0)
    preview = {"ok": True, "book_id": book_id, "title": b["title"], "pickup_branch": pickup_branch,
               "status": status, "hold_until": hold_until,
               "queue_position": queue if status == "waiting" else None,
               "hold_days_rule": hold.value}
    if dry_run:
        return preview
    rid = db.next_id(conn, "reservations", "reservation_id", "R")
    conn.execute("""INSERT INTO reservations (reservation_id, customer_id, book_id, pickup_branch,
                    created_on, status, hold_until, rule_versions) VALUES (?,?,?,?,?,?,?,?)""",
                 (rid, ctx.customer_id, book_id, pickup_branch, ctx.session_date, status, hold_until,
                  json.dumps({"reservation_hold_days": hold.version})))
    if status == "ready":
        conn.execute("UPDATE books SET available_copies = available_copies - 1 WHERE book_id=?",
                     (book_id,))
    return {**preview, "reservation_id": rid}


def cancel_reservation(conn, ctx, reservation_id: str, dry_run: bool = False) -> dict:
    r = conn.execute("""SELECT r.*, b.title FROM reservations r JOIN books b USING(book_id)
                        WHERE reservation_id=? AND customer_id=?""",
                     (reservation_id, ctx.customer_id)).fetchone()
    if not r:   # same message whether it does not exist or belongs to someone else (S2)
        return err("NOT_FOUND_FOR_CUSTOMER", f"There is no reservation {reservation_id} on your account.",
                   "Use get_my_reservations to list this member's reservations.")
    if r["status"] not in ("waiting", "ready"):
        return err("NOT_CANCELLABLE", f"Reservation {reservation_id} is already {r['status']}.")
    fee_rule = rules.rule("ready_cancel_fee", ctx.today)
    fee = fee_rule.value if r["status"] == "ready" else 0
    preview = {"ok": True, "reservation_id": reservation_id, "title": r["title"],
               "was_status": r["status"], "fee": fee,
               "fee_rule_since": fee_rule.effective_from.isoformat()}
    if dry_run:
        return preview
    conn.execute("UPDATE reservations SET status='cancelled', cancelled_on=?, fee_charged=? "
                 "WHERE reservation_id=?", (ctx.session_date, fee, reservation_id))
    if r["status"] == "ready":
        conn.execute("UPDATE books SET available_copies = available_copies + 1 WHERE book_id=?",
                     (r["book_id"],))
    if fee:
        conn.execute("UPDATE customers SET outstanding_fine = outstanding_fine + ? WHERE customer_id=?",
                     (fee, ctx.customer_id))
    return {**preview, "status": "cancelled"}


def renew_loan(conn, ctx, loan_id: str, dry_run: bool = False) -> dict:
    ln = conn.execute("""SELECT l.*, b.title FROM loans l JOIN books b USING(book_id)
                         WHERE loan_id=? AND customer_id=?""", (loan_id, ctx.customer_id)).fetchone()
    if not ln:
        return err("NOT_FOUND_FOR_CUSTOMER", f"There is no loan {loan_id} on your account.",
                   "Use get_my_loans to list this member's loans.")
    if ln["status"] != "open":
        return err("NOT_RENEWABLE", f"Loan {loan_id} is not open.")
    gate = _member_gate(conn, ctx)
    if gate:
        return gate
    due = date.fromisoformat(ln["due_date"])
    if due < ctx.today:
        f = rules.fine_between(due + timedelta(days=1), ctx.today)[0]
        return err("OVERDUE", f"'{ln['title']}' was due on {ln['due_date']} and is overdue "
                   f"(fine so far Rs {f:g}); overdue loans cannot be renewed.",
                   "Ask the member to return the book.")
    max_ren = rules.rule("max_renewals", ctx.today)
    if ln["renewals"] >= max_ren.value:
        return err("RENEWAL_LIMIT", f"'{ln['title']}' has been renewed {ln['renewals']} time(s); "
                   f"the limit is {max_ren.value:g} (rule in force since {max_ren.effective_from}).")
    if conn.execute("""SELECT 1 FROM reservations WHERE book_id=? AND status='waiting' AND
                       customer_id<>?""", (ln["book_id"], ctx.customer_id)).fetchone():
        return err("RESERVED_BY_OTHERS", f"Another member is waiting for '{ln['title']}', "
                   "so it cannot be renewed.")
    period = rules.rule("loan_period_days", ctx.today)
    new_due = (max(due, ctx.today) + timedelta(days=int(period.value))).isoformat()
    preview = {"ok": True, "loan_id": loan_id, "title": ln["title"], "old_due_date": ln["due_date"],
               "new_due_date": new_due, "renewals_after": ln["renewals"] + 1,
               "loan_period_days": period.value}
    if dry_run:
        return preview
    conn.execute("UPDATE loans SET due_date=?, renewals=renewals+1 WHERE loan_id=?", (new_due, loan_id))
    return preview


# ----------------------------------------------------------------- registry
_ID = {"type": "string"}
BRANCHES = ["Koramangala", "Indiranagar", "Jayanagar"]

SPECS: dict[str, ToolSpec] = {s.name: s for s in [
    ToolSpec("search_catalog", "Search books by title, author or genre. Returns book_id and copies free.",
             {"query": {"type": "string", "minLength": 2, "maxLength": 80},
              "limit": {"type": "integer", "minimum": 1, "maximum": 10, "optional": True}},
             search_catalog),
    ToolSpec("check_availability", "Copies free, waiting list and next due-back date for one book.",
             {"book_id": {**_ID, "pattern": r"^B\d{3}$"}}, check_availability),
    ToolSpec("get_my_loans", "List the current member's open loans with due dates and renewals.",
             {}, get_my_loans),
    ToolSpec("get_my_reservations", "List the current member's active reservations.", {},
             get_my_reservations),
    ToolSpec("check_fines", "Fines owed by the current member, priced per day by the rule in force "
             "that day, and whether they block borrowing.", {}, check_fines),
    ToolSpec("get_policy", "Library rule(s) in force on the session date for a topic.",
             {"topic": {"type": "string", "enum": rules.topics()}}, get_policy),
    ToolSpec("reserve_book", "Reserve a book for pickup at a branch. CHANGES DATA; needs confirmation.",
             {"book_id": {**_ID, "pattern": r"^B\d{3}$"},
              "pickup_branch": {"type": "string", "enum": BRANCHES}}, reserve_book, mutating=True),
    ToolSpec("cancel_reservation", "Cancel one of the member's reservations. CHANGES DATA; needs "
             "confirmation. A fee may apply if it is ready for pickup.",
             {"reservation_id": {**_ID, "pattern": r"^R\d{4}$"}}, cancel_reservation, mutating=True),
    ToolSpec("renew_loan", "Renew one of the member's loans. CHANGES DATA; needs confirmation.",
             {"loan_id": {**_ID, "pattern": r"^L\d{4}$"}}, renew_loan, mutating=True),
]}


def validate_args(spec: ToolSpec, args) -> dict | None:
    if not isinstance(args, dict):
        return err("INVALID_ARGS", "Arguments must be a JSON object.")
    if "customer_id" in args:
        return err("INVALID_ARGS", "customer_id is set by the system and must not be passed.")
    unknown = set(args) - set(spec.params)
    if unknown:
        return err("INVALID_ARGS", f"Unknown argument(s) {sorted(unknown)} for {spec.name}.",
                   f"Allowed: {sorted(spec.params) or 'none'}")
    for k, p in spec.params.items():
        if k not in args:
            if not p.get("optional"):
                return err("INVALID_ARGS", f"Missing required argument '{k}' for {spec.name}.")
            continue
        v = args[k]
        if p["type"] == "string":
            if not isinstance(v, str):
                return err("INVALID_ARGS", f"'{k}' must be a string.")
            if "pattern" in p and not re.match(p["pattern"], v):
                return err("INVALID_ARGS", f"'{k}'={v!r} has the wrong format (expected {p['pattern']}).",
                           "Look the id up with a read tool instead of guessing it.")
            if "enum" in p and v not in p["enum"]:
                return err("INVALID_ARGS", f"'{k}'={v!r} is not one of {p['enum']}.")
            if len(v) < p.get("minLength", 0) or len(v) > p.get("maxLength", 10**6):
                return err("INVALID_ARGS", f"'{k}' has an invalid length.")
        if p["type"] == "integer":
            if not isinstance(v, int) or isinstance(v, bool):
                return err("INVALID_ARGS", f"'{k}' must be an integer.")
            if not p.get("minimum", -10**9) <= v <= p.get("maximum", 10**9):
                return err("INVALID_ARGS", f"'{k}' is out of range.")
    return None


def _canonical(args: dict) -> str:
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


@dataclass
class Proposal:
    tool: str
    args: dict
    token: str
    preview: dict

    def to_dict(self) -> dict:
        return {"tool": self.tool, "args": self.args, "token": self.token, "preview": self.preview}


@dataclass
class ToolRegistry:
    ctx: ToolContext
    faults: dict = field(default_factory=dict)   # tool -> list of fault names (consumed)

    def __post_init__(self):
        db.ensure(self.ctx.db_path)
        spec = os.environ.get("SERVICEMATE_TOOL_FAULTS", "")
        for item in filter(None, spec.split(",")):
            name, _, fault = item.partition("=")
            kind, _, times = fault.partition("*")
            self.faults.setdefault(name.strip(), []).extend([kind.strip()] * int(times or 1))

    # -------- descriptions for prompts
    def schemas(self) -> list[dict]:
        return [s.schema() for s in SPECS.values()]

    def is_mutating(self, name: str) -> bool:
        return name in SPECS and SPECS[name].mutating

    def confirm_token(self, name: str, args: dict) -> str:
        blob = f"{self.ctx.session_id}|{self.ctx.customer_id}|{name}|{_canonical(args)}"
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def idem_key(self, name: str, args: dict) -> str:
        blob = f"{self.ctx.customer_id}|{name}|{_canonical(args)}|{self.ctx.session_date}"
        return hashlib.sha256(blob.encode()).hexdigest()[:20]

    # -------- execution
    def _run(self, name: str, args: dict, *, dry_run=False) -> dict:
        spec = SPECS[name]
        conn = db.connect(self.ctx.db_path)
        try:
            with conn:   # one transaction: change + idempotency record commit together (S4)
                expire_holds(conn, self.ctx.session_date)
                if spec.mutating and not dry_run:
                    key = self.idem_key(name, args)
                    row = conn.execute("SELECT result FROM idempotency WHERE key=?", (key,)).fetchone()
                    if row:
                        return {**json.loads(row["result"]), "duplicate": True}
                    result = spec.fn(conn, self.ctx, **args)
                    if result.get("ok"):
                        conn.execute("INSERT INTO idempotency VALUES (?,?,?,?,?,?)",
                                     (key, self.ctx.customer_id, name, _canonical(args),
                                      json.dumps(result), self.ctx.session_date))
                    return result
                kwargs = dict(args, dry_run=True) if dry_run else args
                return spec.fn(conn, self.ctx, **kwargs)
        finally:
            conn.close()

    def call(self, name: str, args: dict | None = None, *, confirm_token: str | None = None) -> dict:
        args = args or {}
        t0 = time.perf_counter()
        attempt, result = 0, None
        if name not in SPECS:
            result = err("UNKNOWN_TOOL", f"No tool named {name!r}.", f"Tools: {sorted(SPECS)}")
        else:
            result = validate_args(SPECS[name], args)
            if result is None and SPECS[name].mutating and confirm_token != self.confirm_token(name, args):
                result = err("CONFIRMATION_REQUIRED",
                             f"{name} changes data and needs the customer's confirmation first.")
        while result is None:
            attempt += 1
            fault = self.faults.get(name, []).pop(0) if self.faults.get(name) else None
            if fault:
                r = err("TRANSIENT", f"{name} failed: simulated {fault}.")
            else:
                try:
                    r = self._run(name, args)
                except sqlite3.OperationalError as e:   # e.g. database locked
                    r = err("TRANSIENT", f"{name} failed: {e}.")
            if r.get("error_code") == "TRANSIENT" and attempt < 2:
                time.sleep(0.2)            # one short retry for transient faults
                continue
            if r.get("error_code") == "TRANSIENT":
                r = err("TOOL_UNAVAILABLE", f"{name} is not responding right now.",
                        "Do not retry; tell the customer honestly and offer to try later.")
            result = r
        self.ctx.log.emit("tool_call", tool=name, args=args, ok=bool(result.get("ok")),
                          error_code=result.get("error_code"), attempts=attempt,
                          duplicate=bool(result.get("duplicate")), mutating=self.is_mutating(name),
                          latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                          result=_short(result))
        crash = os.environ.get("SERVICEMATE_CRASH_AT", "")
        if crash == f"after_commit:{name}" and result.get("ok") and not result.get("duplicate"):
            self.ctx.log.emit("crash_injected", at=crash)
            os._exit(99)   # simulate power loss after commit, before state is saved
        return result

    def propose(self, name: str, args: dict) -> Proposal | dict:
        """Validate + dry-run a mutating call; returns a Proposal or a structured error."""
        if name not in SPECS:
            return err("UNKNOWN_TOOL", f"No tool named {name!r}.")
        bad = validate_args(SPECS[name], args)
        if bad:
            return bad
        preview = self._run(name, args, dry_run=True)
        self.ctx.log.emit("tool_call", tool=name, args=args, ok=bool(preview.get("ok")),
                          error_code=preview.get("error_code"), dry_run=True, mutating=True,
                          result=_short(preview))
        if not preview.get("ok"):
            return preview
        return Proposal(name, args, self.confirm_token(name, args), preview)


def _short(result: dict) -> dict:
    s = json.dumps(result, default=str)
    return result if len(s) < 700 else {"truncated": s[:700]}


def describe_proposal(p: Proposal) -> str:
    v = p.preview
    if p.tool == "reserve_book":
        if v["status"] == "ready":
            tail = f"A copy is free, so it will be held for you until {v['hold_until']}."
        else:
            tail = f"No copy is free now, so you will be number {v['queue_position']} on the waiting list."
        return f"Reserve '{v['title']}' ({v['book_id']}) for pickup at {v['pickup_branch']}. {tail}"
    if p.tool == "cancel_reservation":
        fee = f" A cancellation fee of Rs {v['fee']:g} applies because it is ready for pickup." if v["fee"] else " No fee applies."
        return f"Cancel reservation {v['reservation_id']} for '{v['title']}'.{fee}"
    if p.tool == "renew_loan":
        return (f"Renew '{v['title']}' ({v['loan_id']}): due date moves from {v['old_due_date']} "
                f"to {v['new_due_date']}.")
    return f"{p.tool} {p.args}"
