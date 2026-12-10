# ServiceMate — library service assistant (Group 127, Variant V20)

ConversationalAI Assignment 1. ServiceMate is a conversational assistant for a
public library. It answers questions about loans, reservations, fines and
policies. With the member's confirmation it can **reserve**, **cancel** and
**renew**. The V20 special challenge is **changing rules**: every answer uses
the rule version in force on the session date. The rules change on
2026-12-01 (see `data/seed/rules.json`).

| | |
|---|---|
| Language | Python 3.9+ (standard library only, nothing to `pip install`) |
| LLMs | pluggable: `groq:`, `openai:`, `anthropic:`, `ollama:`, `compat:` (any OpenAI-compatible server, e.g. vLLM on BITS Prayogshala), and `mock` (offline, deterministic) |
| Log | `logs/servicemate.jsonl`: one JSON event per LLM call, tool call, guard, memory op and turn (append-only, unedited) |
| Tests | 29 unit tests + 39 end-to-end conversation cases (`data/test_cases.json`) |
| Team | 3 developers (Dev A = lead); split, Git workflow and hand-out bundles in [OWNERS.md](OWNERS.md) |

## 1. Setup

On the Prayogshala lab (Jupyter notebook only, no terminal) use `notebooks/lab_run.ipynb`
instead; `docs/lab_runbook.md` explains every cell. On your own machine:

```bash
unzip servicemate_lab.zip && cd servicemate
python3 --version              # 3.9 or newer
cp .env.example .env           # add the API keys you will use
python3 -m unittest discover -s tests -t .      # 29 tests, about 2 s, no network
```

## 2. Talk to it

```bash
# interactive; the customer id comes from "login", never from the model
python3 -m servicemate.app --customer C001 --date 2026-11-25 \
    --nlu-model groq:llama-3.1-8b-instant --agent-model groq:llama-3.3-70b-versatile

# one-shot / scripted
python3 -m servicemate.app --customer C002 --date 2026-12-01 --say "renew Clean Code"
python3 -m servicemate.app --customer C001 --date 2026-11-25 --script docs/demo_script.txt
```

Seed members (fictional): C001 Asha (overdue book, ready hold), C002 Vikram
(renewals), C003 Meera (Rs 70 fines on 11-30 are under the old Rs 100 block
limit; on 12-01 the limit drops to Rs 50 and she is blocked; overdue days are
priced Rs 2 before 12-01 and Rs 5 from 12-01), C004 Rohan (suspended), C005 Kavya.
The session date is a flag, so either side of the rule change can be demoed.

Model spec examples:

| spec | needs |
|---|---|
| `groq:llama-3.1-8b-instant`, `groq:llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| `openai:gpt-4o-mini` | `OPENAI_API_KEY` |
| `anthropic:claude-haiku-4-5` | `ANTHROPIC_API_KEY` |
| `ollama:qwen2.5:7b` | a local `ollama serve` |
| `compat:<served-model-name>` | `COMPAT_BASE_URL` (vLLM / Prayogshala endpoint) |
| `mock`, `mock:0.3` | nothing; `:0.3` corrupts 30% of first NLU outputs to test recovery |

## 3. Reproduce every number in the report

```bash
# 1. start from an empty log ONCE, before the final run; never edit it afterwards
rm -f logs/servicemate.jsonl results/*
# 2. main model pair + a second LLM for the comparison (Task 5a) + optional LLM judge (Task 7a)
NLU=groq:llama-3.1-8b-instant AGENT=groq:llama-3.3-70b-versatile \
ALT_NLU=ollama:qwen2.5:7b ALT_AGENT=ollama:qwen2.5:7b \
JUDGE=openai:gpt-4o-mini  eval/run_all.sh
# 3. the three developers fill their columns in results/rating_sheet.csv, then
python3 -m eval.reply_rating score && python3 -m eval.report_tables
```

`run_all.sh` runs the unit tests and then every experiment. Each script
writes `results/<kind>_<run_id>.json`, and `eval/report_tables.py` rebuilds
`report/tables.md` from the newest file of each kind. Every row in a results
file carries the `run_id` of its lines in the log, so each report number can
be traced back to logged LLM and tool calls. Do **not** set
`SERVICEMATE_LOG_PATH` / `SERVICEMATE_RUNTIME_DIR` for the final run.

| script | owner | report task | what it measures |
|---|---|---|---|
| `eval/run_suite.py` | A (lead) | 1, 2 | 39 conversation cases, pass/fail per check; prompt v1 vs v2, zero- vs few-shot |
| `eval/eval_nlu.py` | B | 2 | intent accuracy, slot F1, first-try valid JSON, recovery, on 38 labelled utterances |
| `eval/lifecycle_trace.py` | B | 1(d) | one request step by step with the model's real output and tokens per step |
| `eval/cost_model.py` | B | 5 | tokens per turn by purpose, cost at 1k/10k/100k conversations/month, before/after optimisation |
| `eval/eval_agent.py` | A (lead) | 3 | ReAct agent vs fixed workflow baseline |
| `eval/eval_failures.py` | C | 3(c), 7(b) | 7 injected failures incl. crash after commit + restart |
| `eval/rules_challenge.py` | A (lead) | 6(a) | 14-probe boundary matrix on both sides of 2026-12-01 |
| `eval/reply_rating.py` | B | 7(a) | 28 sampled replies rated 1–5 on 4 criteria by 3 raters (+ optional LLM judge) |
| `eval/eval_memory.py` | C | 4(b–d) | short-term strategies and long-term memory designs |
| `eval/eval_budget.py` | C | 4(e) | what is cut under a token budget, priority vs fifo |
| `eval/eval_quality.py` | C | 6(b) | own improvement: session-start briefing on vs off |

## 4. Layout

```
servicemate/            the assistant
  manager.py            one handle(text) call = one turn (routing, confirmation, memory, guards)
  nlu.py, nlu_rules.py  structured understanding + validation + recovery (rule parser = fallback/mock)
  react.py, baseline.py ReAct agent loop / fixed workflow baseline
  library/              SQLite library DB, versioned rules, 9 tools with safety checks S1–S6
  memory/               short-term strategies, long-term SQLite store with ranked retrieval
  budget.py tokens.py   prompt assembly under a token budget
  state.py privacy.py   saved session state (survives restart), consent / forget / pseudonyms
  briefing.py           own improvement (Task 6b)
  llm/                  provider clients + offline mock, every call logged
prompts/                every prompt as a file (system v1/v2, NLU zero/few-shot, ReAct, judge, ...)
data/                   seed library + rules, 39 test cases, 38 labelled NLU utterances
eval/                   experiments (table above)
tests/                  unit tests
logs/ results/ report/  evidence (committed)
docs/                   architecture, test plan, demo script, lab runbook (.md + .html)
notebooks/lab_run.ipynb the lab run as notebook cells (built by tools/build_notebook.py)
tools/                  lab.py (notebook helpers), split_work.py, md2html.py, build_notebook.py
```

## 5. Notes and limits

* The `mock` model lets everything run offline (CI, grading machines). It is a
  check of the pipeline, **not** a model under test, and it ignores the prompt text.
  The report numbers must come from real-model runs.
* Token counts come from the provider's `usage` field when it is returned
  (`usage_source="api"` in the log); otherwise from a local estimate.
* Prices are in `servicemate/config.py` (`PRICING_USD_PER_MTOK`) and must be
  checked on the day of the final run.
* The log holds no customer text by default: prompts and outputs are stored
  as SHA-256 fingerprints, names as pseudonyms. `SERVICEMATE_LOG_TEXT=1` is for debugging only.
