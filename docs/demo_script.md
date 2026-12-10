# Demo video run-of-show (target 15 min; the spec allows 12–20)

Rules from the spec (Task 8): the video starts with the app launching; it
shows the three evidence-appendix scenarios (confirmation before a change,
recovery from a failure, memory after a restart); each student gets an
equal share; in their share each student **runs their own work, explains one
design decision and one problem they solved**. Keep keys out of the screen:
open `.env` only off-camera.

Before recording (off-camera):

```bash
cd servicemate
export NLU=groq:llama-3.1-8b-instant AGENT=groq:llama-3.3-70b-versatile
python3 -m servicemate.app --reset-db --customer C001 --date 2026-11-20 --say hi   # warm-up, then reset again
python3 -m servicemate.app --reset-db --say hi >/dev/null
```

| Time | Who | Show | Say (design decision / problem solved) |
|---|---|---|---|
| 0:00–1:30 | all | App launching: `python3 -m servicemate.app --customer C001 --date 2026-11-25 --nlu-model $NLU --agent-model $AGENT`; then `docs/architecture.md` diagram | Group 127, V20 library; who owns what |
| 1:30–5:30 | **Dev A (lead)** | 1. **Confirmation before a change**: C001 11-25 `reserve Dnue at Jayanagar` → did_you_mean → proposal → `yes` → R-number. 2. Changing rules: C002 `renew Clean Code` on `--date 2026-11-30` (allowed) and on `2026-12-01` (RENEWAL_LIMIT, rule in force since 12-01). 3. `report/tables.md` T3/T4 (ReAct vs baseline) and T8 (rule boundary matrix) | Decision: mutating tools only run with a confirm token issued by a dry run. Problem: the baseline workflow failed multi-ask T06 and the typo case T11 → ReAct with read-before-write |
| 5:30–9:30 | **Dev B** | 1. `python3 -m eval.lifecycle_trace --nlu-model $NLU --agent-model $AGENT`: a single request with the model's real output and tokens per step. 2. `python3 -m eval.run_suite --nlu-model mock:0.3 --agent-model mock --category multi_ask` + the `nlu` events in the log showing `recovery: extracted / reprompt`. 3. `report/tables.md` T1/T2 (prompt v1 vs v2, zero- vs few-shot) and T10 (cost per turn, monthly INR) | Decision: separate small NLU model + larger agent model (cost). Problem: models wrapped JSON in prose → `extract_json` + one re-prompt + rule fallback |
| 9:30–13:30 | **Dev C** | 1. **Recovery from a failure**: crash after commit (commands below). 2. **Memory after a restart**: session on 12-02 saves the preferred branch with consent; quit; new process on 12-04 `Reserve Atomic Habits` uses the saved branch; `what do you remember about me?`; `forget my preferred branch`. 3. Briefing on return; `report/tables.md` T5/T6/T7 (memory strategies, budget cuts) | Decision: idempotency key stored in the same transaction as the change, so a crash after commit cannot double-book. Problem: the budget cut the agent's own scratch first → priority order |
| 13:30–15:00 | all | `eval/run_all.sh` summary, `logs/servicemate.jsonl` (`jq` one line), limitations | what we would do next |

## Commands for the three evidence scenarios

```bash
sm() { python3 -m servicemate.app --nlu-model "$NLU" --agent-model "$AGENT" "$@"; }   # works in bash and zsh

# (1) confirmation before a change (Dev A, lead)
sm --reset-db --customer C001 --date 2026-11-25      # type: reserve Dnue at Jayanagar   then: yes

# (2) recovery from a failure: crash right after the reservation commits (Dev C)
sm --reset-db --customer C005 --date 2026-11-26 --say "Reserve Sapiens at Koramangala"
SERVICEMATE_CRASH_AT=after_commit:reserve_book sm --customer C005 --date 2026-11-26 --say yes ; echo "exit=$?"   # exit=99
sm --customer C005 --date 2026-11-26 --say yes --say "show my reservations"
#   -> "That reservation was already made (R2003); I did not create a second one."  (one reservation only)
# also: python3 -m eval.eval_failures --nlu-model $NLU --agent-model $AGENT   (F1-F7 table)

# (3) memory after a restart (Dev C)
sm --reset-db --customer C005 --date 2026-12-02 --say "Please remember that my preferred branch is Jayanagar"
sm --customer C005 --date 2026-12-04      # type: Reserve Atomic Habits / what do you remember about me? / forget my preferred branch
```

Seen in a mock rehearsal (a real model's wording will differ):

```
you> Reserve Atomic Habits
bot> (Using your saved preferred branch, Jayanagar.) Reserve 'Atomic Habits' (B013) for pickup at
     Jayanagar. A copy is free, so it will be held for you until 2026-12-07. Shall I go ahead? (yes/no)
```

Note that the hold ends on 12-07: three days, the new rule in force since 12-01.
