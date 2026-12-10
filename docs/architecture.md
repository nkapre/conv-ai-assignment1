# Architecture

## 1. One turn, end to end

```mermaid
flowchart TD
    U[Customer message] --> M["manager.Manager.handle(text)"]
    M --> FP{"yes/no and a proposal<br/>or consent question open?"}
    FP -- "yes (fast path, no LLM)" --> P
    FP -- no --> N["nlu.understand()<br/>LLM purpose=nlu, JSON out"]
    N --> V["validation.extract_json + check()<br/>→ re-prompt once → nlu_rules.parse fallback"]
    V --> P{"manager._handle routing"}
    P -- "open proposal + yes/no" --> X["registry.call(tool, args, confirm_token)<br/>idempotency key, transient retry"]
    P -- "consent / remember / forget / recall" --> MEM["memory.long_term.MemoryStore<br/>privacy.what_do_you_remember"]
    P -- "slot missing" --> Q[ask ONE clarifying question<br/>pending_requests saved]
    P -- "single read intent" --> W["manager._workflow()<br/>1 tool + LLM purpose=respond"]
    P -- "several asks / multi-step / change" --> A["react.run()<br/>LLM purpose=react, thought + action JSON"]
    P -- "out of scope" --> R[polite refusal template]
    A -- "read tool" --> T["library.tools.ToolRegistry.call()"]
    T --> A
    A -- "mutating tool" --> PR["registry.propose() = dry run<br/>proposal + confirm token saved in state"]
    PR --> C[ask for confirmation]
    A -- final_answer --> G["manager._claims_guard()<br/>no 'done' without a successful call"]
    W --> G
    X --> G
    G --> S["state.StateStore.save()<br/>history, task, proposal (survives restart)"]
    S --> E["memory episodes (manager._episodes)<br/>log 'turn' event"]
    E --> OUT[Reply]
```

Every LLM call goes through `llm/base.py: TrackedLLM.complete`, which wraps
the provider client. It logs one `llm_call` event with purpose, model, prompt and completion tokens,
latency, cost, cache hit and output fingerprint. Every tool call goes
through `ToolRegistry.call` or `ToolRegistry.propose`, which log one
`tool_call` event with args, ok, error_code, attempts, duplicate and dry_run.

## 2. Components and owners

| Layer | File / function | Owner | Task |
|---|---|---|---|
| Entry | `app.py: main` (CLI), `eval/harness.py: run_case` (tests) | A | 1 |
| Orchestration | `manager.py: Manager.handle`, `_handle`, `_answer_proposal`, `_run_agent`, `_workflow`, `_claims_guard`, `_forget` | A | 1, 3 |
| Understanding | `nlu.py: understand`, `build_messages`; `validation.py: extract_json`, `check`; `nlu_rules.py: parse` | B | 2 |
| LLM clients | `llm/base.py: make_llm, TrackedLLM, BaseClient`; `llm/providers.py` (OpenAI-compatible, Ollama, Anthropic); `llm/mock.py: MockLLM` | B | 5 |
| Agent | `react.py: run, build_messages, record_outcome`; `baseline.py: plan_next` | A | 3 |
| Tools | `library/tools.py: ToolRegistry.call, propose, confirm_token, idem_key; validate_args`; 9 tools | A | 3 |
| Rules (V20) | `library/rules.py: rule(name, on), fine_between, policy_text, rules_block, change_near` | A | 6a |
| State | `state.py: StateStore.open_session, save, scrub` | C | 4a |
| Memory | `memory/short_term.py: history_text`; `memory/long_term.py: MemoryStore.upsert_fact, retrieve, forget, audit` | C | 4b–d |
| Budget | `budget.py: fit(sections)`; `tokens.py: count_tokens` | C | 4e |
| Privacy | `privacy.py: pseudonym, redact, value_fingerprint, has_explicit_consent` | C | 4d |
| Own improvement | `briefing.py: build, rule_changes_between` | C | 6b |
| Logging | `logger.py: EventLog.emit, tap` | C | all |

## 3. Tool safety (Task 3a)

| # | Check | Where | Error code |
|---|---|---|---|
| S1 | Argument schema: types, required fields, id patterns (`B\d{3}`, `R\d{4}`, `L\d{4}`), branch enum | `validate_args` | `INVALID_ARGS` |
| S2 | Ownership: the customer id comes from the login (`ToolContext`), never from the model; other members' ids look "not found" | each tool's SQL `WHERE customer_id=?` | `NOT_FOUND_FOR_CUSTOMER` |
| S3 | Confirmation: a mutating call needs `confirm_token = sha256(session, customer, tool, args)` that is only issued by `propose` (dry run) and only used after a "yes" | `call` | `CONFIRMATION_REQUIRED` |
| S4 | Idempotency: `idem_key(customer, tool, args, session date)` stored in the same transaction as the change; a replay returns `duplicate: true` | `reserve_book`, `cancel_reservation`, `renew_loan` | — |
| S5 | Structured errors with a hint the agent can act on; transient faults get one retry, then `TOOL_UNAVAILABLE` | `err`, `call` | `TRANSIENT`, `TOOL_UNAVAILABLE` |
| S6 | Loop guards: repeated identical call, unknown tool, invalid output (×2), `max_react_steps=6` | `react.run` | `REPEATED_CALL`, `UNKNOWN_TOOL`, `INVALID_OUTPUT` |
| — | Business rules from the rule version in force on the session date | `library/rules.rule` | `BLOCKED_BY_FINES`, `RENEWAL_LIMIT`, `ACCOUNT_SUSPENDED`, `OVERDUE`, `RESERVED_BY_OTHERS`, `RESERVATION_LIMIT`, `ALREADY_RESERVED`, `ALREADY_BORROWED`, `NOT_CANCELLABLE` |

## 4. Prompt assembly under a token budget (Task 4e)

`react.build_messages` creates sections and `budget.fit` packs them into
`context_budget − reply_reserve` tokens.

| Section | Priority | Can be cut | Typical tokens |
|---|---|---|---|
| system prompt + tool schemas | 0 | no | ≈ 1,380 |
| rules in force on the session date | 0 | no | ≈ 90 |
| requests to complete (state) | 0 | no | 20–60 |
| scratch (steps so far) | 1 | tail kept | 0–600 |
| long-term memory (top-k) | 2 | yes | 0–80 |
| session summary | 3 | yes | 0–120 |
| recent history | 4 | tail kept | 0–450 |

Strategy `priority` cuts the highest number first (history, then summary,
memory, scratch). The `fifo` alternative cuts the cuttable sections in prompt
order. Every call logs a `budget` event with tokens per section and what was cut.

## 5. Changing rules (V20)

`data/seed/rules.json` stores every rule as dated versions. Tools and
prompts ask for `rule(name, session_date)`. Nothing reads "the current
value". Three edge cases:

* **Fines across the change date** are priced day by day (`fine_between`): days ≤ 11-30 at Rs 2, days ≥ 12-01 at Rs 5 (test T35).
* **Grandfathering**: a hold placed before 12-01 keeps the expiry it was given; only new holds get 3 days (T36).
* **The renewal count** is checked against the limit on the day of the renewal, not the day of the loan (T30 vs T31).

## 6. Persistence and restart (Task 4a)

| Store | File | Written | Survives restart |
|---|---|---|---|
| Library data | `runtime/library.db` | tool transactions | yes |
| Session state | `runtime/state/<customer>.json` | after every turn and every ReAct step (`checkpoint`) | yes: open proposal, pending slots, task scratch |
| Long-term memory | `runtime/memory.db` | after consent / outcomes | yes |
| LLM cache | `runtime/cache/cache_<model>.json` | per call | yes (scrubbed on forget) |
| Event log | `logs/servicemate.jsonl` | append-only | yes |

Crash test F7 kills the process right after a reservation commits but
before the state is saved. After the restart, the repeated "yes" hits the
idempotency key and returns `duplicate` instead of reserving a second copy.
