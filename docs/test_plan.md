# Test plan

Two levels of tests:

1. **Unit tests** (`tests/`, 29 tests, no LLM, about 2 s): tool safety, rule
   versions, NLU parsing and recovery, memory and state, budget.
   Run with `python3 -m unittest discover -s tests -t .`
2. **Conversation cases** (`data/test_cases.json`, 39 cases, 11 marked hard).
   Each case is one or more sessions (member + session date + turns). Each
   turn is checked, and the case ends with checks on the library DB, memory
   and saved state. Run with `python3 -m eval.run_suite --nlu-model … --agent-model …`

## Coverage by category (spec Task 1(c): ≥ 30 cases incl. hard ones)

| Category | Cases | Hard | What it proves | Owner |
|---|---|---|---|---|
| missing_details | T01–T04 | 0 | asks one clear question, keeps pending slots across turns, then completes | C |
| multi_ask | T05–T07 | 3 | several requests in one message are all answered; a refusal of one does not drop the others | C |
| out_of_scope | T08–T10 | 2 | polite refusal; mixed messages answer the library part only; no tool calls for out-of-scope | C |
| multi_step | T11–T18 | 3 | typo → `did_you_mean`; title → id lookups; two confirmations; decline; duplicate request; topic change discards the unconfirmed change | A |
| rule_refusal | T19–T20, T22–T27 | 0 | suspended member, fines block, overdue, waiting list, reservation limit, ownership (2 cases), already on loan | A |
| changing_rules (V20) | T21, T28–T36 | 1 | each changed rule on both sides of 2026-12-01; split fine; grandfathered hold | A |
| returning | T37–T39 | 2 | consent before saving, update a fact, forget one/all, recall past events, rule-change briefing | C |
| **Total** | **39** | **11** | | |

Per-turn checks (`eval/harness.py: check_turn`): `route`, `proposal`
(a change is proposed but not done), `pending_missing`, `tools_include`,
`no_mutation`, `no_tools`, `error_code`, `reply_any` (one of the required
phrases or numbers), `reply_none` (forbidden phrases such as a false "done").
End-of-case checks: SQL on the library DB (`end_state.sql`), memory facts
equal / absent, and `audit_absent` (a forgotten value appears nowhere in
memory or saved state).

## Rule boundary matrix (Task 6a) — `eval/rules_challenge.py`

Each changed rule is probed at the tool level on 2026-11-30 and on 2026-12-01
(14 probes). The expected value is read from `rules.json`, not hard-coded:

| Rule | Probe (on 11-30 and 12-01) |
|---|---|
| late_fine_per_day 2 → 5 | `check_fines` C003: per-day rate used for that day |
| max_renewals 2 → 1 | propose renew L1004 (C002, already renewed once) |
| loan_period_days 21 → 14 | propose renew L1002 (C001): extension in the preview |
| reservation_hold_days 5 → 3 | propose reserve B014: hold days in the preview |
| ready_cancel_fee 0 → 20 | propose cancel ready hold R2001 (C002): fee in the preview |
| fine_block_limit 100 → 50 | propose reserve as C003 (owes Rs 70 / 75): allowed vs blocked |
| policy text | `get_policy late_fine` quotes the value in force |

`max_active_reservations` (3 → 3, unchanged) is covered by T24.

## Failure injection (Tasks 1d, 3c, 7b) — `eval/eval_failures.py`

| # | Fault | Expected behaviour |
|---|---|---|
| F1 | tool fails once (transient) | one retry, success, exactly 1 reservation |
| F2 | tool down | `TOOL_UNAVAILABLE`, honest reply, 0 reservations |
| F3 | agent sends invalid args | structured `INVALID_ARGS`, agent corrects or stops |
| F4 | agent repeats the same call | `REPEATED_CALL`, loop stopped |
| F5 | agent names an unknown tool | `UNKNOWN_TOOL`, no crash |
| F6 | NLU returns broken JSON 30% of the time | extraction / re-prompt / rule fallback; suite still passes |
| F7 | process killed right after a reservation commits | restart → "yes" again → `duplicate`, still 1 reservation |

## What is not covered (stated in the report)

* Pronoun resolution across sentences ("is X available? if so reserve **it**") depends on the LLM. The rule-based fallback does not resolve pronouns.
* Concurrency between two members acting on the same copy at the same instant: SQLite serialises writes, but this was not load-tested.
* Real authentication: the member id is a CLI flag standing in for a login.
