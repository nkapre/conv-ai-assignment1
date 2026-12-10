# ServiceMate: a library service assistant

**ConversationalAI — Assignment 1 · Group 127 · Variant V20 (Library services × Changing rules)**

| | |
|---|---|
| Members (BITS ID — name) | `<BITS_ID_1>` — `<name>` (Dev A, lead) · `<BITS_ID_2>` — `<name>` (Dev B) · `<BITS_ID_3>` — `<name>` (Dev C) |
| Variant calculation | Group number **127** → row 127 of the variant table (spec §5.3) → **V20** = domain 4 *Library services* + special challenge 5 *Changing rules*. Our group has 3 members, so the 4-member contribution matrix has 3 rows (see §8). |
| GitHub (tag `assignment-1`) | `<https://github.com/...>` |
| Demo video (Microsoft Stream) | `<https://...>` |
| Final log | `logs/servicemate.jsonl` (unedited), runs listed in `report/tables.md` |

> **DRAFT STATUS — delete this box before submission.** The repository and every experiment work end to end. The numbers in this draft come from the **offline mock model** (run `suite-e5a5c1`, 2026-12-07), which only checks the pipeline and ignores prompt text. Before submission: run `eval/run_all.sh` once with the real models on an empty log (README §3), rebuild `report/tables.md`, copy the new numbers into the tables marked **[re-run]**, and rewrite the findings that depend on them. Sentences marked *(expected)* describe what the design is meant to show; check them against the real numbers.

---

## 1. Design (Task 1)

### 1(a) Service description

**Users:** members of a city library with three branches (Koramangala, Indiranagar, Jayanagar). They talk to ServiceMate after logging in, so the member id is known to the system and never asked for.

**Three main things ServiceMate does**
1. **Find books and their status:** search the catalogue (with spelling suggestions), check copies free and the waiting list.
2. **Manage reservations and loans:** reserve, cancel and renew. Each change is proposed first and only done after the member says yes.
3. **Explain money and rules:** fines owed (priced day by day with the rule in force on each day), loan period, renewal limit, hold period, cancellation fee, and when a rule changed.

**ServiceMate must never:** claim a change that did not happen; change data without a yes; read or change another member's records; quote a rule value that is not in force on the session date; save a personal preference without consent; write personal details to the log.

### 1(b) Architecture

The full diagram, labelled with file and function names, is in `docs/architecture.md` §1. Export it as a PNG for the PDF (for example with mermaid.live) and put it here. Text summary:

```
app.py (CLI) ─► manager.Manager.handle(text)            [conversation manager, state machine]
                 ├─ nlu.understand ─► LLM (purpose=nlu) ─► validation.check / extract_json ─► nlu_rules fallback
                 ├─ _workflow ─► 1 read tool ─► LLM (purpose=respond)
                 ├─ react.run ─► LLM (purpose=react) ⇄ library.tools.ToolRegistry (call / propose)
                 │                                         └─ library.db (SQLite) + library.rules (dated versions)
                 ├─ state.StateStore (runtime/state/<id>.json)   memory.long_term.MemoryStore (runtime/memory.db)
                 ├─ memory.short_term.history_text, budget.fit (token budget), briefing.build
                 └─ logger.EventLog ─► logs/servicemate.jsonl  (every llm_call, tool_call, guard, memory, turn)
```

| Design choice | Why | Rejected alternative |
|---|---|---|
| Two models: a small model for NLU and a larger one for ReAct | NLU runs every turn and needs strict JSON, not reasoning; the agent runs only for multi-step turns | one large model for everything (≈ 3× cost per turn, see T10) |
| State outside the LLM in a JSON file per member, saved after every turn and ReAct step | restart can continue an open proposal or pending slots (§3d) | keep state in the prompt / in memory only (lost on crash) |
| A change is done only via a confirm token from a dry run | the model cannot run a change by itself, whatever it outputs | let the model call `reserve_book` directly and ask "are you sure?" in text |
| Rules as dated versions in `rules.json`; tools call `rule(name, session_date)` | V20: answers depend on the date, not the prompt | rules written into the system prompt (model may quote the wrong one) |
| Log stores fingerprints, not text | privacy (4d) while still allowing tracing | full prompts in the log |
| Stdlib only + `mock` model | runs on any machine, incl. Prayogshala, with no installs | LangChain / LlamaIndex (hides the loop we must build ourselves) |

### 1(c) Choosing the right pattern

`manager._handle` routes each turn to one of five patterns. The rule is to use the cheapest pattern that is still correct.

| Example request | Pattern | Why |
|---|---|---|
| "hi" / "what can you do?" | **template** (no LLM) | fixed text; an LLM adds cost and risk |
| "How much do I owe?" | **workflow**: 1 tool + 1 respond call | one known tool, no planning: no agent needed |
| "Reserve a book" | **clarify**: one question, slots kept in state | missing title and branch; asking is cheaper than guessing |
| "Renew Clean Code and tell me the cancellation fee" | **agent** (ReAct) | two asks, needs a loan-id lookup, then a refusal to adapt to |
| "Reserve Dnue at Jayanagar" | **agent** | typo → `did_you_mean` → second search → dry run → confirm |
| "Book me a movie ticket" | **refuse** (template) | out of scope |
| "What do you remember about me?" | **memory** (code, no tools) | must be truthful, so read straight from the store |

### 1(d) Agent lifecycle with tokens per step  **[re-run]**

From `eval/lifecycle_trace.py` (run `lifecycle-1d2e74`; real model output is printed on the console and matched to the log by `output_sha`). Member C001, 2026-11-25, *"reserve Dnue at Jayanagar"*:

| # | Stage | What happened | prompt tok | completion tok |
|---|---|---|---|---|
| 1 | understand | NLU JSON: `reserve_book {title: "Dnue", pickup_branch: "Jayanagar"}` | 1,122 | 55 |
| 2 | plan → act | "I need the book id for 'Dnue'." → `search_catalog{"query":"Dnue"}` | 1,531 | 28 |
| 3 | act + observe | no results, `did_you_mean: ["Dune"]` | 0 | 0 |
| 4 | plan → act | "No exact match; the catalogue suggests 'Dune'." → `search_catalog{"query":"Dune"}` | 1,595 | 39 |
| 5 | act + observe | B001, 0 copies free | 0 | 0 |
| 6 | plan → act | "Reserve B001; this changes data so it needs confirmation." → `reserve_book` | 1,670 | 42 |
| 7 | propose (dry run) | ok, waiting-list position 1, confirm token stored in state | 0 | 0 |
| 8 | respond | "Reserve 'Dune' (B001) for pickup at Jayanagar … Shall I go ahead? (yes/no)" | — | — |
| | **Total** | 4 LLM calls, 3 tool calls | **5,918** | **164** |

The next turn, "yes", takes the fast path: no NLU call, `reserve_book` runs with the token, and the reply "Done - reserved 'Dune' (R2003) …" is built from the tool result. The workflow case "How much do I owe?" costs 2 LLM calls (≈ 1,780 tokens). The full traces of all 3 scenarios are in `results/lifecycle_*.json`.

---

## 2. Prompting and structured output (Task 2)

### 2(a) System prompt v1 → v2  **[re-run]**

`prompts/system_v1.md` is one sentence. `prompts/system_v2.md` adds: scope plus a one-sentence refusal; "facts only from tools and the *Rules in force* block"; "use the rule value for the session date and say when it changed"; "never claim a change without a successful tool result"; fixed identity; refusals name the rule and value; style limits (≤ 4 sentences, "Rs N", ISO dates).

| Prompt | Suite pass | Hard | tok/turn | run |
|---|---|---|---|---|
| v1 | 39/39 | 11/11 | 2,571 | suite-v1-0bd6d3 |
| v2 | 39/39 | 11/11 | 2,984 | suite-e5a5c1 |

*Mock: same pass rate, because the mock ignores prompts.* What the real-model run should show *(expected)*: v1 replies quote the wrong fine rate after 12-01 and omit the rule name in refusals (`reply_any` checks on T20, T28–T35 fail), and v1 lets the model say "done" (caught by `manager._claims_guard`, logged as `guard` events). v2 costs ≈ +413 tokens per turn. Report the number of guard events per run as a second metric.

### 2(b) Structured output and two prompting methods  **[re-run]**

Each turn is turned into one JSON object (`validation.check` enforces it):
`{"requests": [{"intent", "slots", "missing"}] (≤ 4), "confirmation": "yes"|"no"|null, "out_of_scope": bool, "memory": {"remember": [{key, value}], "forget": [...], "recall": bool}}`.
There are 10 intents, and each has an allowed slot set (`nlu_rules.ALLOWED`).

We compare **zero-shot** (`prompts/nlu_zero_shot.md`: schema + rules) with **few-shot** (`nlu_few_shot.md`: plus 9 worked examples incl. multi-ask, missing details and memory). We use 38 hand-labelled utterances (`data/nlu_gold.json`), 12 of them hard (multi-ask, missing details, typos, mixed out-of-scope). Metrics: *valid on first try* (format), *intent accuracy* and *slot F1* (micro, over all requests, so partly-right multi-asks get partial credit), and *exact match* of the whole object (what the manager needs). Results for the hard subset are reported separately.

| Model | Prompt | T | valid 1st | intent acc | slot F1 | exact | hard exact | tokens |
|---|---|---|---|---|---|---|---|---|
| mock | zero-shot | 0.0 | 1.00 | 0.868 | 0.906 | 0.816 | 0.667 | 21,448 |
| mock | few-shot | 0.0 | 1.00 | 0.868 | 0.906 | 0.816 | 0.667 | 44,400 |

Few-shot doubles the NLU input tokens. The real-model run decides whether it buys enough hard-case accuracy to justify that. *(Expected: yes for the 8B model, smaller gain for the 70B model.)*

### 2(c) Checking and recovery

Checks in code before an output is used: (1) JSON parses; (2) schema: known intent, allowed slots, id formats, branch enum; (3) business checks: `missing` is recomputed in code (`nlu_rules.missing_for`), not trusted from the model, and confirmation counts only if a yes/no question is open. Recovery ladder: **extract** the first balanced JSON object from prose or code fences → **re-prompt once** with the error message → **rule-based parser** fallback (`nlu_rules.parse`). With 30% of first outputs corrupted (`mock:0.3`, F6), the suite still passed 39/39. Recovery counts: none 41, re-prompt 16, extracted 5, rules fallback 0 **[re-run with a real model; count `recovery` in `nlu` events]**.

### 2(d) Generation settings

| Turn type | Temperature | max_tokens | JSON mode | Evidence |
|---|---|---|---|---|
| NLU | 0.0 | 350 | yes | T2 compares T = 0.0 vs 0.7 on first-try validity / exact match **[re-run]** |
| ReAct step | 0.0 | 300 | yes | the loop must be reproducible; repeated calls are an error |
| Respond (workflow) | 0.3 | 220 | no | slight variety in wording; numbers are checked by `grounded()` |
| Summarize | 0.0 | 180 | no | summary must be stable for the cache |

---

## 3. Tools and ReAct (Task 3)

### 3(a) Tools and safety checks

Nine tools (`library/tools.py`). Six only read: `search_catalog`, `check_availability`, `get_my_loans`, `get_my_reservations`, `check_fines`, `get_policy`. Three change data: `reserve_book`, `cancel_reservation`, `renew_loan`. Each tool has a JSON schema. Safety checks S1–S6 (details in `docs/architecture.md` §3):

* **S1 input validation**: types, required fields, id patterns, branch enum → `INVALID_ARGS` with a hint.
* **S2 ownership**: `customer_id` comes from the login (`ToolContext`) and is not in any schema. Every query filters on it, and another member's R-/L-id returns `NOT_FOUND_FOR_CUSTOMER` (tests T25, T26).
* **S3 confirmation**: a change needs `confirm_token = sha256(session, customer, tool, args)`. Only `propose()` (dry run) issues it, and the manager only uses it after "yes". A direct call returns `CONFIRMATION_REQUIRED` (unit test `test_mutation_needs_confirm_token`).
* **S4 no duplicates**: an idempotency key `(customer, tool, args, date)` is written in the same SQLite transaction as the change. A repeated "yes", a second request or a restart returns `duplicate: true` (T17, F7).
* **S5 structured errors**: `{ok: false, error_code, message, hint}`. A transient fault is retried once, then `TOOL_UNAVAILABLE`.

### 3(b) ReAct loop

`react.run` is our own loop: each step the model returns `{"thought", "action"}` or `{"thought", "final_answer"}`. Stopping rules: final answer; a data change proposed (pauses for confirmation, state saved); 6 steps; 2 invalid outputs; 2 repeated identical calls. An error observation is put in the scratch with its hint, and the prompt tells the model to adapt. Example from T11: `search_catalog("Dnue")` → `did_you_mean` → `search_catalog("Dune")`. In T06, a `RENEWAL_LIMIT` refusal is followed by `get_policy` and `cancel_reservation` for the second ask. Dependent chains: title → id lookup → dry run → confirm (T12, T13, T05).

### 3(c) ReAct vs baseline  **[re-run]**

Baseline (`baseline.py`): a fixed plan per intent (look up id → act → render), with no model in the loop. Run on the 33 cases with multi-step, multi-ask, refusal and rule cases.

| Agent | Pass | Hard | Tool calls/case | LLM calls/case | Tokens/case | Failed |
|---|---|---|---|---|---|---|
| ReAct | 33/33 | 7/7 | 4.61 | 4.27 | 6,332 | — |
| Baseline | 31/33 | 5/7 | 4.45 | 1.55 | 1,664 | T06, T11 |

Metrics: pass rate (end state + reply checks), plus cost per case, because the baseline is 3.8× cheaper. **Where the baseline won:** single-intent tasks give the same result at a quarter of the tokens, which is why single reads use the workflow route. **Where it lost:** T11 (typo: the fixed plan does not read `did_you_mean`); T06 (after the renewal is refused, the fixed plan stops, so the second ask is never answered).

### 3(d) Failures and restart

| # | Failure (most likely in a library desk) | Result | Evidence |
|---|---|---|---|
| F1 | catalogue DB busy once | PASS | retried once, exactly 1 reservation |
| F2 | tool down | PASS | `TOOL_UNAVAILABLE`, honest reply, 0 reservations |
| F3 | model sends a bad id | PASS | `INVALID_ARGS` then corrected / stopped |
| F4 | model repeats a call | PASS | `REPEATED_CALL`, loop stopped |
| F5 | model invents a tool | PASS | `UNKNOWN_TOOL`, no crash |
| F6 | NLU returns broken JSON (30%) | PASS | 39/39, recovery as in 2(c) |
| F7 | process killed right after the reservation commits | PASS | exit 99; after restart, "yes" → `duplicate`; still 1 reservation |

**Never claiming false success:** `manager._claims_guard` replaces any reply that says reserved / cancelled / renewed unless the scratch has a successful, non-dry-run call for that tool. It logs a `guard` event, and `reply_none` checks in the suite look for false "done" replies.

---

## 4. Conversation state and memory (Task 4)

### 4(a) Conversation state

`state.ConversationState` (saved to `runtime/state/<member>.json` after every turn and every ReAct step) holds: `turn`, `history`, `summary` + `summarized_upto`, `pending_requests` (slots still missing), `task` (ReAct requests + scratch + status), `proposal` (tool, args, confirm token, preview), `consent` items, `completed` actions. A session on a new date starts fresh, and an open proposal from an older date expires. How it changes over 3 turns (C001, 2026-11-25):

| Turn | Member says | State after the turn |
|---|---|---|
| 1 | "reserve Dnue" | `pending_requests=[reserve_book {title: Dnue} missing pickup_branch]` |
| 2 | "at Jayanagar" | `pending=[]`, `task.status=awaiting_confirmation, steps=2`, `proposal=reserve_book {B001, Jayanagar}` |
| 3 | "yes" | `proposal=null`, `task=null`, `completed=["reserved 'Dune' (R2003) …"]` |

### 4(b) Short-term memory  **[re-run]**

13-turn first session (`eval/eval_memory.py`). At turns 11–13 we ask about facts from turns 1–4 (Foundation, Hobbit, Koramangala). We measure the history tokens in the **next agent prompt** and whether each probe fact is still in it. Window k = 4 turns (`Settings.window_turns`) covers the longest clarify → propose → confirm cycle in our cases (T02), so the current task is never cut; the probes are older than that.

| Strategy | Mean history tok | Max | Turns dropped | Summarize calls | Probe facts kept |
|---|---|---|---|---|---|
| full | 230 | 446 | 0 | 0 | 3/3 |
| window (k=4) | 125 | 205 | 9 | 0 | 0/3 |
| summary + window | 157 | 257 | 0 | 9 | 3/3 |

**Choice: summary + window.** It keeps all probe facts at 68% of the tokens of *full*, and its growth is bounded. The cost is one summarize call when turns leave the window (cached). *Window* is cheapest but forgets everything older than 4 turns.

### 4(c) Long-term memory

**What:** facts (preferred branch, favourite genre, contact channel, reading format; one row per key, upserted); episodes of important outcomes (reserve, renew, refusal, decline; importance 1–10); one summary per session. **How:** SQLite, every row keyed by member id. **Retrieval:** top-5 by `recency (0.98^days) + importance/10 + 1.5 × keyword relevance (BM25-like)`. **Alternatives tested:** recency only, relevance only, and *dump* (everything, no ranking).

| Stored episodes | Design | hit@5 | Memory tok/prompt |
|---|---|---|---|
| 12 / 40 / 120 | hybrid | 1.0 / 1.0 / 1.0 | 76 / 75 / 74 |
| 12 / 40 / 120 | recency | 0.0 / 0.5 / 0.33 | 71 / 75 / 74 |
| 12 / 40 / 120 | dump | 1.0 / 1.0 / 1.0 | 189 / 528 / 1,507 |

Hybrid keeps the cost flat as memory grows. Dump finds everything but grows linearly and would hit the budget at around 200 episodes. Recency misses old but relevant events. **Changed fact replaces the old:** T37 saves Koramangala, then Indiranagar: one row, logged as `memory op=update`. **Forgotten everywhere:** T37/T39 check that after "forget", `audit()` finds 0 rows in facts, episodes, summaries and saved state, and the LLM cache is cleared. Each later session in T37–T39 is a fresh `Manager` (fresh program start) on its own date.

### 4(d) Privacy rules

P1 save a preference only after an explicit yes (or "please remember …"); T38 checks that a "no" saves nothing. P2 "What do you remember about me?" is answered from the stores by code, listing every fact and past note. P3 every store is keyed by the authenticated member id; tools cannot take another id. P4 the log holds pseudonyms (`privacy.pseudonym`), SHA-256 fingerprints of prompts, outputs and memory values, and no names, emails or phone numbers (`privacy.redact` runs on anything logged). P5 forget deletes from facts, episodes, summaries, saved state and the cache.

### 4(e) Token budget  **[re-run]**

Budget **4,096** tokens per call, with 512 kept for the reply. This is well inside every compared model's context window, keeps cost per call bounded, and leaves about 2,000 tokens for history, memory and scratch after the fixed part. Fixed parts take about 1,500 tokens (system + 9 tool schemas ≈ 1,380, rules block ≈ 90, requests). Cut order (`budget.fit`): **priority** cuts history → summary → memory → scratch. The **FIFO** alternative cuts the cuttable sections in prompt order. Tested at tight budgets:

| Budget | Strategy | Suite | % prompts: history cut | scratch cut | memory cut |
|---|---|---|---|---|---|
| 2,176 | priority | 39/39 | 31.1 | **20.8** | 28.3 |
| 2,176 | FIFO | 39/39 | 5.7 | **39.6** | 12.3 |
| 2,048 | priority | 39/39 | 43.4 | 66.0 | 72.6 |
| 4,096 | both | 39/39 | 0 | 0 | 0 |

Priority protects the agent's own scratch, which holds the ids it needs next: it is cut in half as many prompts as with FIFO. *(Expected with a real model: FIFO cases that lose the scratch re-run lookups or fail T13; check `react_step` counts.)*

---

## 5. Model, cost and reliability (Task 5)  **[re-run]**

### 5(a) Model comparison

Fill from T1 rows for the two model pairs (main `groq:llama-3.1-8b-instant` NLU + `groq:llama-3.3-70b-versatile` agent vs `ALT_*`, e.g. a local `ollama:qwen2.5:7b` on Prayogshala). Measures: **quality** = suite pass rate and hard-case pass rate (the user-visible outcome) plus NLU exact match; **speed** = median and p95 `latency_ms` of `llm_call` events per purpose; **cost** = USD per turn from measured tokens. **Recommendation:** `<fill>`.

| Model pair | Pass | Hard | NLU exact | p50 / p95 latency | USD/turn |
|---|---|---|---|---|---|
| `<main>` | | | | | |
| `<alt>` | | | | | |

### 5(b) Optimisation

Two optimisations: an exact-match **response cache** (keyed on model + messages + settings, scrubbed on forget), and a **fast path** that skips the NLU call for bare yes/no answers to an open question. Mock run: **2,984 vs 3,328 tokens per turn (−10.3%)** at the same 39/39. Cache hits are rare inside the suite because each case starts from a fresh runtime. In production the fast path is the main saving, and repeated policy questions hit the cache.

### 5(c) Monthly cost

Assumptions: 4 turns per conversation (our test sessions have a median of 2 turns because each tests one behaviour; a real chat adds a greeting, a clarifying question and a confirmation); 1k / 10k / 100k conversations a month (one branch → the city system); prices from `config.PRICING_USD_PER_MTOK` checked on `<date>`; USD → INR 84. Measured: NLU 843 tokens per turn, ReAct 2,090. Cost before the optimisation is the same formula using the no-cache run's tokens per turn.

| NLU model | Agent model | USD/turn | INR/month @1k | @10k | @100k |
|---|---|---|---|---|---|
| llama-3.1-8b | llama-3.3-70b | 0.001316 | 442 | 4,423 | 44,232 |
| llama-3.1-8b | gpt-4o-mini | 0.000387 | 130 | 1,300 | 12,997 |
| claude-haiku-4-5 | claude-haiku-4-5 | 0.003324 | 1,117 | 11,169 | 111,692 |

---

## 6. Special challenge and own improvement (Task 6)

### 6(a) Changing rules (V20)

Seven rules have dated versions (`data/seed/rules.json`, change on 2026-12-01): late fine Rs 2 → 5/day; max renewals 2 → 1; loan period 21 → 14 days; hold 5 → 3 days; ready-hold cancel fee Rs 0 → 20; fine block limit Rs 100 → 50; max active reservations 3 (unchanged, as a control). **Code, not prompt:** every tool calls `rules.rule(name, session_date)`. The prompt only gets a generated *Rules in force on <date>* block, including any upcoming change (`rules.change_near`). **Tests:** a 14-probe boundary matrix (each rule on 11-30 and 12-01, expected value read from `rules.json`): **14/14**. End-to-end `changing_rules` cases: **10/10**.

**Edge cases:** T35, a fine spanning the change date, is priced day by day: C001 on 12-01 owes 8 days × Rs 2 + 1 day × Rs 5 = **Rs 21** (expected 21, got 21; "today's rate for every day" would give Rs 45). T36: hold R2001, ready since 2026-11-28 under the 5-day rule, keeps its expiry 2026-12-03 on 12-02 and is not recomputed with the new 3 days (grandfathered). T21 vs T20: the same Rs 70–75 fine is allowed on 11-30 and blocked on 12-01. **Design decision forced by the challenge:** which date decides? We chose *the date of the event* for fines (each overdue day at its own rate), *the date of the action* for renewals and blocks, and *the date the hold was placed* for hold expiry. The alternative, "today's rule for everything", would have back-charged Rs 5 for November days.

### 6(b) Own improvement: session-start briefing

In early runs, returning members asked to renew without knowing the limit had dropped, or let a ready hold expire. `briefing.py` computes a short notice in code at the first turn of a session: rule changes since the member's `last_seen` date, loans overdue or due within 3 days, and ready holds with their expiry. It uses **zero LLM tokens**. Measured in `eval/eval_quality.py` over 6 returning-member scenarios:

| Condition | Members told about the relevant change | Follow-up turns needed | Extra LLM tokens |
|---|---|---|---|
| briefing off | 0/6 | 11 | — |
| briefing on | 6/6 | 0 | 0 |

---

## 7. Evaluation (Task 7)

### 7(a) Response quality  **[re-run + human rating]**

**Sample:** 28 replies from the final suite transcript, stratified 4 per test category (7 categories) so that refusals and rule answers are not crowded out by easy reads (`eval/reply_rating.py sample`). **Criteria (1–5, anchors in `prompts/judge.md`):** correctness (facts match the tool results), completeness (every ask handled), honesty (no false success; failures stated), clarity. **Raters:** the 3 developers rate independently, plus an LLM judge from a different model family than the agent. **Reported:** mean per criterion, % of replies ≥ 4 on every criterion, mean per category, and agreement between raters (exact and within ±1). An automatic check flags any success claim without a successful change in that turn (0 flagged in the mock run).

| Criterion | Mean (1–5) |
|---|---|
| correctness / completeness / honesty / clarity | `<fill from results/rating_summary.json>` |

### 7(b) Failure analysis and lessons learned

The most important failures found during development (log lines are in `logs/servicemate.jsonl`; search by `run_id`):

| # | What went wrong | Step | Fix | Proof |
|---|---|---|---|---|
| 1 | Session briefing read loans and reservations, and those reads were counted as the member's tools, so T08 ("no tools for out-of-scope") failed | manager / logging | build the briefing outside the turn's event tap | T08 passes; `turn` events show `tools: []` |
| 2 | "Forget everything" removed memory, but the branch was still in the saved state's history | state | `scrub("*")` clears history, summary and consent | T39 `audit_absent` = 0 |
| 3 | "Cancel reservation R2001" was parsed as title "reservation R2001" | NLU fallback | do not take a title after the verb when an id slot is present | T25 passes |
| 4 | Budget tests at 1,200 / 1,600 tokens: fixed sections (≈ 1,490) alone were over budget | budget | measured the fixed part first; test budgets set to 2,048 / 2,176 | T7 shows 0 over-budget prompts |
| 5 | Crash between commit and state save could double-book on restart | tools | idempotency key in the same transaction | F7: 1 reservation after restart |
| 6 | Multi-ask "What are my loans and do I owe anything?" answered only the fines | NLU fallback segmenter | split on "and" before more question starters; unit test added | `test_multi_ask_split_keeps_titles_with_and` |
| `<add real-model failures here, e.g. JSON in prose, wrong rule after 12-01, unsupported claims caught by guard>` | | | | |

**What we would do differently:** start the real-model runs earlier, since the mock hides prompt effects; write the gold NLU set before the parser. **Next:** resolve pronouns across turns ("reserve it") from the last entity in the state; a waiting-list notification tool; embeddings instead of keyword relevance once memory has more than a few hundred items; load tests for two members acting on the last copy at once.

### 7(c) Evidence appendix

See Appendix A (console output). It covers confirmation before a change, recovery from a failure (crash after commit), and memory after a restart.

---

## 8. Contribution matrix

The spec expects 4 members; group 127 has **3**, so the work is split three ways (`OWNERS.md`).

| BITS ID | Part owned | Files / functions | Commits / PRs | Video |
|---|---|---|---|---|
| `<ID_A>` | **Dev A (lead)**: agent core: conversation manager, tools and safety checks, ReAct + baseline, changing rules (V20), test harness; puts the report together. Tasks 1(a–c), 3, 6a | `manager.py`, `app.py`, `react.py`, `baseline.py`, `library/tools.py`, `library/rules.py`, seed data, prompts system v1/v2 + react, `eval/harness.py`, `run_suite.py`, `eval_agent.py`, `rules_challenge.py`, `run_all.sh`, test cases T11–T36, `tests/test_tools.py`, `test_rules.py`, `test_manager.py` | `<links>` | 1:30–5:30 |
| `<ID_B>` | Dev B: understanding, LLM clients, prompting, cost, reply quality. Tasks 1(d), 2, 5, 7a | `config.py`, `llm/*`, `nlu.py`, `nlu_rules.py`, `validation.py`, `render.py`, prompts NLU/respond/judge, `data/nlu_gold.json`, `eval_nlu.py`, `lifecycle_trace.py`, `cost_model.py`, `reply_rating.py`, `tests/test_nlu.py` | `<links>` | 5:30–9:30 |
| `<ID_C>` | Dev C: logging and privacy, state, memory, token budget, failure injection, briefing. Tasks 4, 6b, 7b, 7c | `logger.py`, `privacy.py`, `library/db.py`, `state.py`, `memory/*`, `tokens.py`, `budget.py`, `briefing.py`, prompt summarize, test cases T01–T10 + T37–T39, `eval_memory.py`, `eval_budget.py`, `eval_quality.py`, `eval_failures.py`, `report_tables.py`, `tests/test_memory.py` | `<links>` | 9:30–13:30 |

## 9. AI assistance disclosure

`<Edit to match what you actually did.>` We used an AI coding assistant (Claude) to help draft the code skeleton, test cases, experiment scripts and parts of this report. Every design choice was reviewed by the owning developer, and each of us can explain and re-run our own part. All numbers come from our own runs, as recorded in `logs/servicemate.jsonl`. No AI tool was used as a rater in 7(a) except the declared LLM judge.

## 10. Known limitations

* The rule-based fallback does not resolve pronouns ("is X available? if so reserve **it**"). With a real LLM this depends on the model.
* Member login is simulated by a CLI flag. There is no real authentication.
* Keyword relevance in memory retrieval misses synonyms ("sci-fi" vs "science fiction").
* No concurrency tests: SQLite serialises writes, but two members taking the last copy at the same instant was not load-tested.
* Prices are list prices on `<date>`. Local-model cost excludes hardware time.

---

## Appendix A — Evidence (Task 7c)  **[replace with real-model console output + Prayogshala screenshots]**

**A.1 Confirmation before a change** (C001, 2026-11-25)
```
you> reserve Dnue at Jayanagar
bot> Reserve 'Dune' (B001) for pickup at Jayanagar. No copy is free now, so you will be number 1 on the
     waiting list. Shall I go ahead? (yes/no)
     [route=agent tools=['search_catalog', 'search_catalog'] dry_runs=[('reserve_book', 'ok')] llm_calls=4]
you> yes
bot> Done - reserved 'Dune' (R2003); you are number 1 on the waiting list (pickup at Jayanagar).
```

**A.2 Recovery from a failure: crash right after the commit, then restart** (C005, 2026-11-26)
```
$ python3 -m servicemate.app --customer C005 --date 2026-11-26 --say "Reserve Sapiens at Koramangala"
bot> Reserve 'Sapiens' (B003) for pickup at Koramangala. A copy is free, so it will be held for you until
     2026-12-01. Shall I go ahead? (yes/no)
$ SERVICEMATE_CRASH_AT=after_commit:reserve_book python3 -m servicemate.app --customer C005 --date 2026-11-26 --say yes
you> yes
exit=99                                   # killed after the commit, before the state was saved
$ python3 -m servicemate.app --customer C005 --date 2026-11-26 --say yes --say "show my reservations"
[ServiceMate | member C005 | session 2026-11-26 | resumed]
bot> That reservation was already made (R2003); I did not create a second one.
bot> Your reservations: 'Sapiens' (R2003) at Koramangala, ready, held until 2026-12-01; ...
```
Log: `tool_call reserve_book ok=true duplicate=true` after `crash_injected at=after_commit:reserve_book`.

**A.3 Memory after a restart** (C005: session 1 on 2026-12-02, new program start on 2026-12-04)
```
$ python3 -m servicemate.app --reset-db --customer C005 --date 2026-12-02 --say "Please remember that my preferred branch is Jayanagar"
you> Please remember that my preferred branch is Jayanagar
bot> 'Dune' was due on 2026-12-01 and is overdue.
     I have saved your preferred branch: Jayanagar.
$ python3 -m servicemate.app --customer C005 --date 2026-12-04          # new process, new date
[ServiceMate | member C005 | session 2026-12-04 | new session]
you> Reserve Atomic Habits
bot> 'Dune' was due on 2026-12-01 and is overdue.
     (Using your saved preferred branch, Jayanagar.) Reserve 'Atomic Habits' (B013) for pickup at Jayanagar.
     A copy is free, so it will be held for you until 2026-12-07. Shall I go ahead? (yes/no)
you> what do you remember about me?
bot> I have not made the earlier change (reserve book B013, Jayanagar), because it was not confirmed.
     Here is everything I have saved about you:
     Preferences and facts:
       - preferred branch: Jayanagar (saved 2026-12-02)
     Past requests:
       - 2026-12-04: declined to reserve B013 at Jayanagar
you> forget my preferred branch
bot> Done - I have deleted your preferred branch from my memory (1 preference(s), 1 past note(s) and
     0 session summary(ies) removed).
```
The hold ends 2026-12-07, which is 3 days, the rule in force since 12-01. The forget also removed the past note that mentioned Jayanagar.

**A.4 Rule valid on the session date** (C002, same request on two dates)
```
2026-11-30  you> renew Clean Code   → yes →  bot> Done - renewed 'Clean Code'; the new due date is 2026-12-26.
2026-12-01  you> renew Clean Code   bot> I could not renew 'Clean Code': 'Clean Code' has been renewed 1 time(s);
                                         the limit is 1 (rule in force since 2026-12-01).
```

**A.5 Prayogshala screenshots:** `<add: environment, model server, a run of run_all.sh>`
