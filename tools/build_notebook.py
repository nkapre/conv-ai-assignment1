"""Build notebooks/lab_run.ipynb, the lab notebook (owner: Dev A, lead).

    python3 tools/build_notebook.py          # -> notebooks/lab_run.ipynb (no outputs)

The cells live here as plain text so they can be reviewed in a pull request.
The commands they call are in tools/lab.py; the steps are explained in
docs/lab_runbook.md. Change all three together.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    ("md", """# ServiceMate: lab run notebook (Group 127, V20)

Run this notebook **from top to bottom**, one cell at a time (Shift+Enter). The full
explanation of every step is in `docs/lab_runbook.md` (or `lab_runbook.html`).

* Cells marked **ONCE** must run exactly once, because the log must stay unedited.
* 📸 marks the cells whose output is a required screenshot (S1–S7).
* While a cell runs, it shows `In [*]` on the left; when done, a number such as `In [7]`.
  Every helper prints something; if a cell shows nothing at all, it is still waiting.
* After a **kernel restart** or a new lab session, run **cell 1.1 and cell 2.1** again (and 2.3 if
  the model servers stopped). Without them the helpers stop with a message saying so.
* Long jobs (the model servers, the final run) keep running if you close the tab.
  Re-open the notebook, run **cell 1.1** and **2.1** again, then the status cell.
* To see results at any time: `show_results()` (files + report tables), `show_log()` (last log events).
* No git is needed. The code comes from `servicemate_lab.zip`; at the end, cell 7.3 makes a ZIP to download."""),

    ("md", "## Phase 1: get the code and check it\n\nUpload `servicemate_lab.zip` into **the same folder as this notebook**. "
           "**1.1** unpacks it there (into `servicemate/`) the first time, then loads the helpers. "
           "Run 1.1 first every time you open the notebook. (If you opened the copy inside `servicemate/notebooks/`, "
           "1.1 simply uses that folder.)"),
    ("code", """# 1.1  unpack servicemate_lab.zip next to this notebook (first time), then load the helpers  (run first, every time)
import os, time, zipfile
from pathlib import Path
FRESH = False        # True = put the current folder aside (renamed, not deleted) and unpack the ZIP again

HERE = Path.cwd()
ZIP = HERE / "servicemate_lab.zip"
def _find_repo():
    for p in [HERE, *HERE.parents, HERE / "servicemate"]:
        if (p / "servicemate" / "app.py").exists():
            return p
REPO = _find_repo()
if REPO is not None and FRESH and ZIP.exists() and REPO == HERE / "servicemate":
    old = REPO.with_name("servicemate_old_" + time.strftime("%Y%m%d-%H%M%S"))
    REPO.rename(old); print("put the old folder aside as", old.name); REPO = None
if REPO is None:
    assert ZIP.exists(), f"servicemate_lab.zip not found in {HERE}: upload it into this folder (next to the notebook)"
    zipfile.ZipFile(ZIP).extractall(HERE)
    print("unpacked", ZIP.name, "into", HERE / "servicemate")
    REPO = _find_repo()
assert REPO and (REPO / "tools" / "lab.py").exists(), (
    f"{REPO} is an OLD copy without tools/lab.py. Upload the new servicemate_lab.zip here, "
    "set FRESH = True in this cell and run it again (the old folder is renamed, not deleted).")
os.chdir(REPO)
%run tools/lab.py"""),
    ("code", """# 1.2  Python version, GPU, unit tests, offline suite          📸 S1 (the nvidia-smi table)
check_python()
gpu()
py("-m", "unittest", "discover", "-s", "tests", "-t", ".")                 # expect: Ran 29 tests ... OK
py("-m", "eval.run_suite", "--nlu-model", "mock", "--agent-model", "mock", "--tag", "lab-check", "--quiet")   # expect 39/39"""),

    ("md", "## Phase 2: start the models on the lab GPU\n\n**2.1** chooses the models. "
           "With about 24 GB of GPU memory use the 3B + 1.5B pair; if only one model fits, set `SECOND = None`. "
           "`OFFLINE = True` rehearses the whole notebook with the mock model, without a GPU."),
    ("code", """# 2.1  choose the models
OFFLINE = False      # True = rehearsal with the mock model (no GPU, no vLLM)
MAIN   = dict(name="qwen7b", hf="Qwen/Qwen2.5-7B-Instruct", port=8000, mem=0.55)
SECOND = dict(name="qwen3b", hf="Qwen/Qwen2.5-3B-Instruct", port=8001, mem=0.30)
# about 24 GB:  MAIN = dict(name="qwen3b", hf="Qwen/Qwen2.5-3B-Instruct", port=8000, mem=0.55)
#               SECOND = dict(name="qwen1p5b", hf="Qwen/Qwen2.5-1.5B-Instruct", port=8001, mem=0.30)
# one model only: SECOND = None   (then Phase 4b)
configure(MAIN, SECOND, offline=OFFLINE)"""),
    ("code", """# 2.2  install vLLM (ONCE per lab account, several minutes)
install_vllm()                 # if the venv cannot be created: install_vllm(into="kernel")"""),
    ("code", """# 2.3  start the servers and wait until they answer (first start downloads the models)   📸 S2
start_vllm(MAIN); start_vllm(SECOND)
wait_ready(MAIN) and wait_ready(SECOND)
servers()
gpu()"""),
    ("code", """# 2.4  point ServiceMate at the servers (.env, stays on the lab)
write_env()"""),

    ("md", "## Phase 3: smoke test with the real models\n\nIf a case fails, read the reason printed under it. "
           "To fix a prompt here: in the file browser open `servicemate/prompts/`, right-click the file → "
           "**Open With → Editor**, change it, save (Ctrl+S), run 3.1 again. Make the same change in your home copy."),
    ("code", """# 3.1  smoke test
smoke()"""),

    ("md", "## Phase 4: final run (ONCE)\n\n**4.1** first shows what it will do. Change it to `final_run(confirm=True)` "
           "to start. It empties the log and `results/`, then runs `eval/run_all.sh` in the background: "
           "about 2,600 LLM calls, 1–2 hours. You may close the tab while it runs."),
    ("code", """# 4.1  ONCE: start the final run
final_run(confirm=False)       # -> final_run(confirm=True) to start"""),
    ("code", """# 4.2  where is it? (run any time, also after re-opening the notebook and running 1.1 + 2.1)
status()"""),
    ("code", """# 4.3  keep watching until it ends (interrupting this cell does not stop the run)   📸 S3 when FINISHED OK
watch()
tail("run_all.out", 25)"""),
    ("code", """# 4.4  look at the results: the files in results/ and the report tables (report/tables.md)
show_results()"""),
    ("md", "### Phase 4b: model comparison when only one model fits\n\nOnly if `SECOND = None` in 2.1. "
           "Run after 4.2 says FINISHED OK."),
    ("code", """# 4b  stop the main server, start the 3B model, run the comparison suite and the judge
# compare_single_gpu()"""),

    ("md", "## Phase 5: the three evidence scenarios (Task 7c)\n\nEach cell is one screenshot. "
           "They also go into the log, which is expected."),
    ("code", """# 5.1  S4: confirmation before a change                                             📸 S4
sm("--reset-db", "--customer", "C001", "--date", "2026-11-25", "--say", "reserve Dnue at Jayanagar", "--say", "yes")"""),
    ("code", """# 5.2  S5: crash right after the reservation commits, then restart                   📸 S5
sm("--reset-db", "--customer", "C005", "--date", "2026-11-26", "--say", "Reserve Sapiens at Koramangala")
sm("--customer", "C005", "--date", "2026-11-26", "--say", "yes", crash_at="after_commit:reserve_book")   # exit=99
sm("--customer", "C005", "--date", "2026-11-26", "--say", "yes", "--say", "show my reservations")
# expected: exit=99, then "already made (R....); I did not create a second one", one reservation only"""),
    ("code", """# 5.3  S6: memory after a restart, then forgetting                                  📸 S6
sm("--reset-db", "--customer", "C005", "--date", "2026-12-02", "--say", "Please remember that my preferred branch is Jayanagar")
sm("--customer", "C005", "--date", "2026-12-04", "--say", "Reserve Atomic Habits", "--say", "what do you remember about me?",
   "--say", "forget my preferred branch", "--say", "what do you remember about me?")
# expected: the saved branch is used after the restart; after "forget" it is gone"""),
    ("code", """# 5.4  optional: the V20 rule change across 2026-12-01, and one log line
sm("--reset-db", "--customer", "C002", "--date", "2026-11-30", "--say", "renew Clean Code")
sm("--reset-db", "--customer", "C002", "--date", "2026-12-01", "--say", "renew Clean Code")
import json; print(json.dumps(json.loads(Path("logs/servicemate.jsonl").read_text().splitlines()[-1]), indent=2))"""),

    ("code", """# 5.5  check: the evidence runs above are in the log (one line per event, newest last)
show_log(20)
# only the tool calls:  show_log(10, event="tool_call")     only the guards:  show_log(10, event="guard")"""),

    ("md", "## Phase 6: human rating of replies (Task 7a)\n\nThe final run (Phase 4) writes `results/rating_sheet.csv` "
           "(28 sampled replies) near its end, so Phase 4 must say **FINISHED OK** first.\n\n"
           "1. Run **6.1**: it checks that the sheet exists (and says what to do if it does not), and shows how many "
           "replies each rater has done.\n2. In the file browser open `results/`, right-click `rating_sheet.csv` → "
           "**Download**.\n3. Each student fills **their own** columns (`devA_*`, `devB_*`, `devC_*`) with 1–5 per "
           "criterion, using the anchors in `prompts/judge.md`, without looking at the others first.\n"
           "4. Save as CSV with the same name, **Upload** it back into `results/` (replace the file), run 6.1 again "
           "to see the counts, then **6.2**."),
    ("code", """# 6.1  is the rating sheet there, and how far is each rater?
rating_sheet()"""),
    ("code", """# 6.2  score the ratings and fill table T12 (after the filled sheet is uploaded)
rating_score()
show_results()"""),

    ("md", "## Phase 7: reproducibility record, stop the servers, download\n\n7.3 makes one ZIP of the whole folder "
           "(code, the unedited log, `results/`, `report/tables.md`), without `.env`. Download it and keep it: "
           "the report, the screenshots and the submission ZIP are built from it at home."),
    ("code", """# 7.1  reproducibility record                                                        📸 S7
env_record()"""),
    ("code", """# 7.2  stop the model servers (frees the GPU)
stop_vllm(MAIN); stop_vllm(SECOND)"""),
    ("code", """# 7.3  ZIP everything for download (no .env inside), then right-click it in the file browser -> Download
pack_results()"""),
    ("md", "Phase 8 (report, PDF, video, tag, ZIP) is done at home; see `docs/lab_runbook.md`."),
]


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def main():
    out = ROOT / "notebooks" / "lab_run.ipynb"
    out.parent.mkdir(exist_ok=True)
    nb = build()
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:02d}"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
