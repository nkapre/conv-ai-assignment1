# Lab runbook: the whole lab run from one Jupyter notebook on Prayogshala

The Prayogshala lab gives you **only a Jupyter notebook**, with no terminal. So the lab
work runs from one notebook, `notebooks/lab_run.ipynb`. Its cells call the repo's
Python files for you. This runbook explains each cell: what it does, what output to
expect, and which output to screenshot. It gets the code onto the lab GPU and produces
every result the assignment asks for, then covers the download and the submission ZIP.
No git is used: the code comes from `servicemate_lab.zip`. Cells marked
**(once)** must run exactly once, because the log must stay unedited.

| Phase | Where | What | Notebook cells | Time |
|---|---|---|---|---|
| 0 | home | Have `servicemate_lab.zip` and `lab_run.ipynb` ready | | done at home |
| 1 | lab | Upload the notebook + ZIP, unpack, offline check | 1.1, 1.2 | 10 min |
| 2 | lab | Start two open models on the lab GPU | 2.1 – 2.4 | 15–30 min (first download) |
| 3 | lab | Smoke test with the real models | 3.1 | 10 min |
| 4 | lab | **Final run (once)**: every experiment, one unedited log | 4.1 – 4.4 | about 1–2 h, unattended |
| 5 | lab | The three evidence scenarios + screenshots | 5.1 – 5.5 | 20 min |
| 6 | lab + home | Human rating of 28 replies | 6.1, 6.2 | 30 min per rater |
| 7 | lab | Reproducibility record, stop servers, download the results ZIP | 7.1 – 7.3 | 10 min |
| 8 | home | Report, PDF, video, submission ZIP | | at home |

---

## How the notebook works

* **Always start with cell 1.1.** The first time it unpacks `servicemate_lab.zip` next to the notebook; afterwards it finds that folder. Then it loads the helpers from `tools/lab.py`. After a kernel restart or when you re-open the notebook, run **1.1** and **2.1** again before any other cell.
* **No shell needed.** A notebook cell can't keep a `cd`, an `export` or a `tail -f` from one line to the next. So every step is a small Python function that runs the right command with the notebook's own Python and streams its output into the cell.
* **Long jobs keep running** if you close the tab or the kernel restarts: the two model servers and the final run. Cell **4.2** tells you where the run is.
* **No git, no tokens.** Every run's log header records a `code_sha` fingerprint of the code, prompts and data instead of a commit id.
* **Run cells one at a time** (Shift+Enter) and wait for each to finish (`[*]` turns into a number).
* **Every helper prints.** `sm()` starts with a `▶ ServiceMate with compat:qwen7b ...` line and ends with `exit=0 (OK, 12s)`. If a cell shows nothing at all, it is still running (`[*]`); if it shows `STOP: ...`, do what the message says (usually: run 1.1 + 2.1, or 2.3 to restart a model server).

### Checking results

| To see | Run | Where it is on disk |
|---|---|---|
| Is the final run still going, did it finish? | `status()` (cell 4.2) | `run_all.out`, `run_all.exit` |
| The result files and the report tables | `show_results()` (cell 4.4) | `results/*.json`, `report/tables.md` |
| What the app just did (tool calls, guards, memory, LLM calls) | `show_log()` (cell 5.5), e.g. `show_log(10, event="tool_call")` | `logs/servicemate.jsonl` (one JSON event per line, no customer text) |
| Are the model servers up? | `servers()` | `~/vllm-logs/<name>.log` |
| The rating sheet and how far each rater is | `rating_sheet()` (cell 6.1) | `results/rating_sheet.csv` |

You can also open any of these files from the file browser (double-click; for `.csv`, right-click → Open With → Editor).

What each helper calls:

| Helper (in the cells) | Runs |
|---|---|
| `py("-m", "<module>", ...)` | `python -m <module>` with the notebook's Python, e.g. `eval.report_tables` |
| `sm("--customer", ..., "--say", ...)` | `servicemate.app` with the main model (`crash_at=` injects a crash) |
| `smoke()` | `servicemate.app` once + `eval.run_suite --ids T01 T05 T21 T37` |
| `final_run(confirm=True)` | empties the log and `results/`, then `eval/run_all.sh` in the background |
| `status()`, `watch()` | progress of the final run (`run_all.out`, LLM calls in the log) |
| `install_vllm()`, `start_vllm()`, `wait_ready()`, `stop_vllm()`, `servers()` | the vLLM model servers (logs in `~/vllm-logs/`) |
| `write_env()` | creates `.env` from `.env.example` with the server addresses |
| `env_record()` | writes `results/environment.txt` |
| `pack_results()` | one ZIP of the folder (code, log, results, tables) without `.env`, for download |
| `tail(path)` | the last lines of any file, e.g. `tail("~/vllm-logs/qwen7b.log")` |

## Phase 0: before the lab (at home)

1. Have the two files ready on your machine:
   * `servicemate_lab.zip` (the whole project);
   * `lab_run.ipynb` (also inside the ZIP, at `servicemate/notebooks/lab_run.ipynb`).
2. Optional check at home: unzip it, then `python3 -m unittest discover -s tests -t .` inside `servicemate/` gives 29 tests OK.

## Phase 1: get the code onto the lab

1. In JupyterLab's file browser, open (or create) the folder you want to work in, e.g. your home folder.
2. Click **Upload** (↑) and upload **both** `lab_run.ipynb` and `servicemate_lab.zip` into that **same folder**.
3. Open `lab_run.ipynb` there and choose the **Python 3** kernel.
4. Run **1.1** and then **1.2**.

1.1 unpacks the ZIP into `servicemate/` next to the notebook the first time; on every later run it just finds that
folder. If an older `servicemate/` is already there, set `FRESH = True` in 1.1 and run it once: the old folder is
renamed to `servicemate_old_<date-time>` (not deleted) and the ZIP is unpacked again. Then set it back to `False`.

```python
# 1.1  unpack servicemate_lab.zip next to this notebook (first time), then load the helpers  (run first, every time)
FRESH = False        # True = put the current folder aside (renamed, not deleted) and unpack the ZIP again
...                  # finds or unpacks ./servicemate, then %run tools/lab.py
```

```python
# 1.2  Python version, GPU, unit tests, offline suite          📸 S1 (the nvidia-smi table)
check_python()
gpu()
py("-m", "unittest", "discover", "-s", "tests", "-t", ".")                 # expect: Ran 29 tests ... OK
py("-m", "eval.run_suite", "--nlu-model", "mock", "--agent-model", "mock", "--tag", "lab-check", "--quiet")   # expect 39/39
```

What you should see:

| Cell | Expected output |
|---|---|
| 1.1, first time | `unpacked servicemate_lab.zip into /home/<you>/servicemate` then `lab helpers loaded; repo = /home/<you>/servicemate; code fingerprint 73fdda1e5121` (the fingerprint differs if any file changes) |
| 1.1, later | only the `lab helpers loaded ...` line |
| 1.2 | `OK (3.9 or newer)`, the `nvidia-smi` table, `Ran 29 tests ... OK`, `39/39 passed \| hard 11/11` |

If both checks pass, the code is complete. Anything that fails after this is about the model connection.

## Phase 2: start the models on the lab GPU (vLLM)

Two models are needed: the **main** model for every experiment, and a **second** one for
the model comparison (Task 5a). Both are open models that need no Hugging Face login.

```python
# 2.1  choose the models
OFFLINE = False      # True = rehearsal with the mock model (no GPU, no vLLM)
MAIN   = dict(name="qwen7b", hf="Qwen/Qwen2.5-7B-Instruct", port=8000, mem=0.55)
SECOND = dict(name="qwen3b", hf="Qwen/Qwen2.5-3B-Instruct", port=8001, mem=0.30)
configure(MAIN, SECOND, offline=OFFLINE)
```

GPU memory (the `nvidia-smi` table from 1.2):

* **40 GB or more:** the settings above fit both models.
* **About 24 GB:** use `Qwen2.5-3B-Instruct` (main) + `Qwen2.5-1.5B-Instruct` (second). The two alternative lines are in the cell as comments.
* **Only one model fits:** set `SECOND = None`, and run the comparison after the final run (Phase 4b).
* **No GPU yet:** `OFFLINE = True` rehearses every cell with the built-in mock model.

```python
# 2.2  install vLLM (once per lab account, several minutes)
install_vllm()                 # if the venv cannot be created: install_vllm(into="kernel")
```

```python
# 2.3  start the servers and wait until they answer (first start downloads the models)   📸 S2
start_vllm(MAIN); start_vllm(SECOND)
wait_ready(MAIN) and wait_ready(SECOND)
servers()
gpu()
```

```python
# 2.4  point ServiceMate at the servers (.env, stays on the lab)
write_env()
```

* **2.2:** installs vLLM into `~/vllm-env`, so the notebook's own packages stay as they are. On a later login it prints `already installed`.
* **2.3:** prints `waiting ...` with the newest log line every 20 s. On the first start it downloads about 15 GB for the 7B model. It ends with `qwen7b: READY on port 8000`, `qwen3b: READY on port 8001`, and both servers in `nvidia-smi` (screenshot **S2**).
* **2.4:** prints the `COMPAT_*` lines it wrote and `OK: .env stays on the lab` (Phase 7's download ZIP leaves it out). `compat:qwen7b` now goes to port 8000 and `compat:qwen3b` to port 8001 (`COMPAT_BASE_URL_<NAME>` picks the server per model). There are no secrets in it: the local servers need no key.

## Phase 3: smoke test with the real models

```python
# 3.1  smoke test
smoke()
```

Expected:

* A refusal for C002 citing the renewal limit and the rule in force since 2026-12-01.
* `4/4 passed` for T01, T05, T21 and T37.

If a case fails, read the reason printed under it before the final run. To fix a prompt on the lab:
in the file browser open `servicemate/prompts/`, right-click the file → **Open With → Editor**, change it,
save (Ctrl+S) and run 3.1 again. Make the same change in your home copy (or simply use the downloaded ZIP from Phase 7).
These smoke runs go into the log too. That is fine, because Phase 4 starts from an empty log.

## Phase 4: final run (once)

```python
# 4.1  ONCE: start the final run
final_run(confirm=False)       # -> final_run(confirm=True) to start
```

```python
# 4.2  where is it? (run any time, also after re-opening the notebook and running 1.1 + 2.1)
status()
```

```python
# 4.3  keep watching until it ends (interrupting this cell does not stop the run)   📸 S3 when FINISHED OK
watch()
tail("run_all.out", 25)
```

```python
# 4.4  look at the results: the files in results/ and the report tables (report/tables.md)
show_results()
```

* **4.1** first only prints what it will do (`NLU=compat:qwen7b AGENT=compat:qwen7b ALT_NLU=compat:qwen3b ... JUDGE=compat:qwen3b`). Change it to `confirm=True` and run it again. It empties `logs/servicemate.jsonl` and `results/`, then starts `eval/run_all.sh` in the background. Output goes to `run_all.out`.
* **Size:** about 2,600 LLM calls (39 cases × several configurations plus the experiments), so it takes 1–2 hours on a lab GPU. A free hosted API tier (e.g. Groq) has daily token limits well below this, which is why the lab GPU is used.
* **Progress:** 4.2 / 4.3 print `RUNNING for 37 min | LLM calls in the log: 1,210 of about 2,600`.
* **Judge:** the second model is the judge (`JUDGE`), so the main model does not grade its own replies. Say so in Task 7(a).
* **Done when:** the status line says `FINISHED OK` and `run_all.out` ends with `wrote report/tables.md`. Take screenshot **S3** of the last ~25 lines (the token and cost table). `FAILED (exit N)` means a step broke; its error is in the lines shown.
* **While it runs:** don't run any other cell that calls the app or an eval script (Phases 3, 5 and 6). Their lines would mix into the final log.
* **Results:** 4.4 lists `results/` (newest first) and shows `report/tables.md` (T1–T12) as formatted tables.
* **Afterwards:** don't touch `logs/servicemate.jsonl`, except by running the app and eval cells.

What the run produces, and where it goes in the report:

| Spec requirement | Script (inside `run_all.sh`) | Result file | Table in `report/tables.md` | Report section |
|---|---|---|---|---|
| ≥ 30 test cases incl. hard ones, all categories | `run_suite` | `suite_suite-*.json` | T1 + per category | 1(c), test results |
| Prompt v1 vs v2 | `run_suite --prompt-version v1` | `suite_suite-v1-*.json` | T1 | 2(a) |
| Two prompting methods, structured output, recovery | `run_suite --nlu-mode zero_shot`, `eval_nlu` | `nlu_*.json` | T2 | 2(b), 2(c), 2(d) |
| Lifecycle with tokens per step | `lifecycle_trace` | `lifecycle_*.json` | T11 | 1(d) |
| ReAct vs a baseline | `eval_agent` | `suite_agent-*.json` | T3 | 3(c) |
| Tool failures, restart | `eval_failures` | `failures_*.json` | T4 | 3(d), 7(b) |
| Short-term strategies, long-term designs, budget | `eval_memory`, `eval_budget` | `memory_*.json`, `budget_*.json` | T5, T6, T7 | 4(b)–4(e) |
| Special challenge V20 | `rules_challenge` | `rules_*.json` | T8 | 6(a) |
| Own improvement | `eval_quality` | `quality_*.json` | T9 | 6(b) |
| Compare models | `run_suite` with `ALT_*`, `eval_nlu` | `suite_suite-alt-*.json` | T1, T2 | 5(a) |
| Optimisation, cost before/after, monthly cost | `run_suite --no-cache`, `cost_model` | `cost_*.json` | T10 | 5(b), 5(c) |
| Response quality | `reply_rating sample / judge / score` | `rating_sheet.csv`, `rating_summary.json` | T12 | 7(a) |

### Phase 4b: model comparison when only one model fits on the GPU

Only if `SECOND = None` in 2.1. Run it after 4.2 says `FINISHED OK`: remove the `#` in cell 4b, then run it.

```python
# 4b  stop the main server, start the 3B model, run the comparison suite and the judge
compare_single_gpu()
```

It stops the main server, starts `Qwen2.5-3B-Instruct` on port 8001, and runs
`eval.run_suite --tag suite-alt`, `eval.reply_rating judge` and `eval.report_tables`.
This gives the T1 model comparison. T2 (NLU) then has the main model only; say so in 5(a).

## Phase 5: the three required evidence scenarios (Task 7c)

Run each cell with the real model and take a screenshot of its output (**S4, S5, S6**).
They also appear in the log, which is expected. Each session opens with a short briefing
(e.g. `'Dune' was due on 2026-12-01 and is overdue.`): that is the own improvement from Task 6(b).

```python
# 5.1  S4: confirmation before a change                                             📸 S4
sm("--reset-db", "--customer", "C001", "--date", "2026-11-25", "--say", "reserve Dnue at Jayanagar", "--say", "yes")
```

```python
# 5.2  S5: crash right after the reservation commits, then restart                   📸 S5
sm("--reset-db", "--customer", "C005", "--date", "2026-11-26", "--say", "Reserve Sapiens at Koramangala")
sm("--customer", "C005", "--date", "2026-11-26", "--say", "yes", crash_at="after_commit:reserve_book")   # exit=99
sm("--customer", "C005", "--date", "2026-11-26", "--say", "yes", "--say", "show my reservations")
```

```python
# 5.3  S6: memory after a restart, then forgetting                                  📸 S6
sm("--reset-db", "--customer", "C005", "--date", "2026-12-02", "--say", "Please remember that my preferred branch is Jayanagar")
sm("--customer", "C005", "--date", "2026-12-04", "--say", "Reserve Atomic Habits", "--say", "what do you remember about me?",
   "--say", "forget my preferred branch", "--say", "what do you remember about me?")
```

```python
# 5.5  check: the evidence runs above are in the log (one line per event, newest last)
show_log(20)
```

Each `sm()` call prints `▶ ServiceMate with compat:qwen7b: 2 message(s), first: 'reserve Dnue at Jayanagar'`, then the
conversation (`you>` / `bot>` lines), then `exit=0 (OK, 9s)`. 5.5 shows the same runs from the log side: `tool_call` lines
(`tool=reserve_book ok=True`), `guard`, `memory` and `llm_call` lines, with their times.

| Cell | Expected |
|---|---|
| 5.1 | The misspelt "Dnue" is matched to `Reserve 'Dune' (B001) for pickup at Jayanagar ... Shall I go ahead? (yes/no)`; only after `yes` comes `Done - reserved 'Dune' (R....)` |
| 5.2 | `exit=0`, then `exit=99` (the crash), then `That reservation was already made (R....); I did not create a second one`, and `show my reservations` lists it once |
| 5.3 | `I have saved your preferred branch: Jayanagar.`; after the restart `(Using your saved preferred branch, Jayanagar.)`; `what do you remember` lists it; after `forget` the bot says `I don't have anything saved about you.` |

Cell **5.4** (optional) gives two more screenshots: the V20 rule change (C002 `renew Clean Code`
on 2026-11-30 and on 2026-12-01), and the last log line pretty-printed.

The video uses the same conversations (`docs/demo_script.md`). Record it on the lab with the
notebook, or at home with the mock model. Open `.env` only off-camera.

## Phase 6: human rating of replies (Task 7a)

You do not create the rating sheet. The final run writes `results/rating_sheet.csv` (28 replies sampled from the
main suite) near its end, so **Phase 4 must say `FINISHED OK` first**.

```python
# 6.1  is the rating sheet there, and how far is each rater?
rating_sheet()
```

```python
# 6.2  score the ratings and fill table T12 (after the filled sheet is uploaded)
rating_score()
show_results()
```

1. Run **6.1**. It prints the full path of the sheet and `devA 0/28 rated` etc. If the sheet is missing it says why:
   * the final run has not started or is still running: finish Phase 4, then run 6.1 again;
   * the run stopped after the main suite: 6.1 makes the sheet from that suite's transcript (the same step `run_all.sh` runs) and notes that the run did not finish OK.
2. In the file browser open `results/`, right-click `rating_sheet.csv` → **Download**.
3. Each student fills **their own** columns (`devA_*`, `devB_*`, `devC_*`) with scores 1–5 for each criterion. Use the anchors in `prompts/judge.md`. Don't look at the other raters' scores first.
4. Save as CSV with the **same name**, **Upload** it back into `results/` (replace the file), run 6.1 again to see the counts, then **6.2**.

6.2 prints the mean per criterion, the % of replies with every criterion ≥ 4, and the agreement between raters. T12 in `report/tables.md` is then filled in.

## Phase 7: reproducibility record, stop the servers, download

The brief asks for model ids, quantisation, inference framework, batch sizes, workloads,
library versions and measurement procedure. Cell 7.1 collects them in one place.

```python
# 7.1  reproducibility record                                                        📸 S7
env_record()
```

It writes `results/environment.txt`: the GPU (name, memory, driver), the Python version, the code fingerprint, the vLLM and torch versions, and the run header from the log (settings, temperatures, `code_sha`).

Write in the report:

* model ids `Qwen/Qwen2.5-7B-Instruct` / `Qwen2.5-3B-Instruct`, and the vLLM version;
* dtype bf16 (no quantisation), `--max-model-len 8192`;
* batch = one request at a time (sequential);
* the temperatures from the run header;
* workload = the 39 cases in `data/test_cases.json`;
* token counts from the API `usage` field (`usage_source=api`);
* the code fingerprint (`code_sha`), which ties the log to the exact code in the submission ZIP.

```python
# 7.2  stop the model servers (frees the GPU)
stop_vllm(MAIN); stop_vllm(SECOND)
```

```python
# 7.3  ZIP everything for download (no .env inside), then right-click it in the file browser -> Download
pack_results()
```

* **7.3** prints `wrote /home/<you>/servicemate_after_lab_<date-time>.zip (... files, ... MB; no .env inside)`. It holds the code, the unedited `logs/servicemate.jsonl`, `results/`, `report/tables.md` and the docs; `.env`, `runtime/` and caches are left out.
* In the file browser, go to the folder above `servicemate/`, right-click the ZIP → **Download**. Keep it safe: the lab copy may be wiped when the session ends.
* Share it with the other two developers (they need `results/rating_sheet.csv` and the report tables).

## Phase 8: report, PDF, video, tag, ZIP (at home)

1. **Report numbers:**
   * Unzip `servicemate_after_lab_<date-time>.zip` and open `servicemate/report/tables.md`.
   * In `report/report.md`, replace every section marked **[re-run]** with the real numbers and run ids.
   * Write the model names, the cost table (with prices checked on the run date) and the reproducibility record.
   * Every number must come from `tables.md` / `results/`, which come from the log.
2. **Page 1:**
   * The variant calculation (Group 127 → V20) and all BITS IDs.
   * The video link (and the repo link, if your team publishes the folder).
   * Delete the DRAFT box.
3. **Contribution matrix:** each person's files (`OWNERS.md`) and their video timestamps.
4. **Figures and screenshots:**
   * Export the architecture diagram (`docs/architecture.md`) with mermaid.live → PNG.
   * Add screenshots S1–S7 to the evidence appendix.
5. **PDF:** `pandoc report/report.md -o report.pdf`, or paste into Word / Google Docs and export. At most 10 pages plus appendices.
6. **Video:** 12–20 min on Microsoft Stream, shared with faculty. Every member appears, with an equal share (`docs/demo_script.md`).
7. **Submission ZIP** (by the student who uploads it), from the downloaded folder:

```bash
mkdir sub && cp report.pdf sub/ && (cd sub && unzip -q ../servicemate_after_lab_*.zip)
(cd sub && zip -qr ../<BITS_ID>_V20_MP1.zip . -x '*/.env') && unzip -l <BITS_ID>_V20_MP1.zip | tail -3
```

Before zipping, copy any report edits into `sub/servicemate/report/`. Do not change anything in `logs/` or `results/`.

## Final checklist (from the brief)

- [ ] Variant calculation and every BITS ID on page 1, plus the video link
- [ ] Test plan covers every category (`docs/test_plan.md`; T1 per-category table)
- [ ] Memory works after a restart and forgotten facts do not come back (S6)
- [ ] Log file included and unedited; report numbers match it (run ids in the tables)
- [ ] The submission ZIP has the code, the unedited log and `results/`; README commands work in it
- [ ] Video link opens for faculty; every member appears
- [ ] AI assistance disclosed in the report; no keys or personal data in repo, report or video
- [ ] ZIP named `<BITS_ID>_V20_MP1.zip` and opens without errors

## Troubleshooting

| Symptom | Fix |
|---|---|
| `NameError: name 'py' is not defined` (or `sm`, `status`, ...) | the kernel was restarted: run cell 1.1 again |
| `NameError: name 'MAIN' is not defined` | run cell 2.1 again |
| `SyntaxError: invalid syntax` after pasting a shell command into a cell | use the notebook's cells; a shell line needs `!` in front (e.g. `!nvidia-smi`) |
| `AssertionError: servicemate_lab.zip not found in ...` in 1.1 | upload the ZIP into the folder the message names (the notebook's folder) |
| `... is an OLD copy without tools/lab.py` in 1.1 | upload the new ZIP there, set `FRESH = True` in 1.1, run it once, set it back to `False` |
| 1.1 uses an older `servicemate/` folder | same: `FRESH = True` once (the old folder is renamed, not deleted) |
| `TOO OLD: ServiceMate needs Python 3.9` | Kernel → Change Kernel → a newer Python 3, then run 1.1 again |
| `install_vllm()` fails creating the venv | `install_vllm(into="kernel")` |
| `pip install vllm` blocked, or no GPU | `OFFLINE = True` rehearses everything; for real numbers use a hosted API for the main model (`groq:` with `GROQ_API_KEY` in `.env`), expect free-tier limits |
| `qwen7b: the server stopped` in 2.3 | read the log lines it prints; `CUDA out of memory`: smaller models, lower `mem`, `max_len=4096` in the dict, or `SECOND = None` (Phase 4b) |
| `Connection refused` during a cell | `servers()`; if a server is down, run 2.3 again (it only starts the missing one) |
| Many suite failures with the real model | look at the printed reason; most are wording checks (`reply_any`). Fix the prompt in the lab editor (Phase 3), then start Phase 4 again (4.1 empties the log) |
| `status()` says `STOPPED (no exit code ...)` | the lab session ended and killed the run: start again from cell 4.1 |
| A cell shows no output for a while | normal during `install_vllm()` and the first model download; output appears in bursts |
| `FileNotFoundError: ... results/rating_sheet.csv` | the final run has not written it yet: run cell 6.1 (`rating_sheet()`), which says what to do |
| Phase 5 cells show nothing | the cell is still running (`[*]`); if it ends with `STOP: ...` follow the message (run 1.1 + 2.1, or 2.3). Then `show_log()` |
| `rating_sheet.csv` overwritten | `reply_rating sample` will not overwrite a sheet that has scores unless `--force` is given |
| The download ZIP is large | it includes the log; that is expected (it must be submitted unedited) |
