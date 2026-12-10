"""Helpers for running ServiceMate from a Jupyter notebook (owner: Dev A, lead).

The lab offers only a Jupyter notebook, with no terminal. notebooks/lab_run.ipynb
loads this file with ``%run tools/lab.py`` and calls the functions below.

* Every command runs as a subprocess of the notebook's own Python, and its
  output is streamed into the cell.
* Long jobs (the vLLM servers and the final run) start in their own session.
  They keep running if the browser tab closes or the kernel restarts; re-run
  ``status()`` to see where they are.
* No git needed: the code comes from servicemate_lab.zip, and pack_results() makes the
  ZIP to download at the end.
* Standard library only. Nothing here needs a shell, except ``eval/run_all.sh``,
  which is started with bash.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:                                   # pasted into a cell instead of %run
    ROOT = Path.cwd()

PY = os.environ.get("SM_PYTHON") or sys.executable  # Python used for every ServiceMate command
VLLM_ENV = Path.home() / "vllm-env"
VLLM_LOGS = Path.home() / "vllm-logs"
RUN_OUT, RUN_EXIT, RUN_PID = ROOT / "run_all.out", ROOT / "run_all.exit", ROOT / "run_all.pid"
EXPECTED_CALLS = 2600

CONFIG = {"main": None, "second": None, "offline": None,   # None = cell 2.1 not run yet
          "vllm_py": str(VLLM_ENV / "bin" / "python")}
_PROCS: dict = {}


# ------------------------------------------------------------------ running commands


def _env(extra=None) -> dict:
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHON": PY}
    env.update({k: str(v) for k, v in (extra or {}).items()})
    return env


def run(cmd, env=None, cwd=None, echo=True) -> int:
    """Run ``cmd`` (a list of arguments), stream its output into the cell, return the exit code."""
    cmd = [str(c) for c in cmd]
    if echo:
        print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=str(cwd or ROOT), env=_env(env), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        p.terminate()
        print("\n[stopped by you]")
    return p.wait()


def py(*args, env=None) -> int:
    """Run ``python -m ...`` (or a script) with the notebook's Python, e.g. py("-m", "eval.report_tables")."""
    return run([PY, *args], env=env)


def tail(path, n=25) -> None:
    p = Path(path).expanduser()
    if not p.exists():
        print(f"({p} does not exist yet)")
        return
    lines = p.read_text(errors="replace").splitlines()
    print("\n".join(lines[-n:]))


# ------------------------------------------------------------------ models


def model(which="main") -> str:
    """The ServiceMate model id for "main" or "second", e.g. compat:qwen7b (mock when offline)."""
    m = CONFIG[which] or (CONFIG["main"] if which == "second" else None)
    if CONFIG["offline"] or not m:
        return "mock"
    return f"compat:{m['name']}"


def configure(main: dict, second: dict | None = None, offline: bool = False) -> None:
    """Choose the models. main/second are dicts: name, hf (Hugging Face id), port, mem (GPU share)."""
    CONFIG.update(main=main, second=second, offline=offline)
    if offline:
        print("OFFLINE rehearsal: every model is the built-in mock; no GPU or vLLM is used.")
    print(f"main model   : {model('main')}" + ("" if offline else f"  ({main['hf']}, port {main['port']})"))
    if second and not offline:
        print(f"second model : {model('second')}  ({second['hf']}, port {second['port']})")
    elif not offline:
        print("second model : none on this GPU, use Phase 4b after the final run")


def check_python() -> bool:
    v = sys.version_info
    print(f"notebook Python {v.major}.{v.minor}.{v.micro} at {PY}")
    if v < (3, 9):
        print("TOO OLD: ServiceMate needs Python 3.9 or newer. Pick a newer kernel (Kernel -> Change Kernel), "
              "or see the runbook's troubleshooting table.")
        return False
    print("OK (3.9 or newer)")
    return True


def gpu() -> int:
    if not shutil.which("nvidia-smi"):
        print("nvidia-smi not found: this session has no NVIDIA GPU (fine for the offline rehearsal)")
        return 1
    return run(["nvidia-smi"])


def install_vllm(into: str = "venv") -> int:
    """Install vLLM once. into="venv" (~/vllm-env, keeps the notebook's own packages untouched) or "kernel"."""
    if CONFIG["offline"]:
        print("offline: vLLM not needed")
        return 0
    if into == "kernel":
        CONFIG["vllm_py"] = sys.executable
    vpy = CONFIG["vllm_py"]
    if Path(vpy).exists() and run([vpy, "-c", "import vllm; print('vllm', vllm.__version__, 'already installed')"],
                                  echo=False) == 0:
        return 0
    if into == "venv" and not Path(vpy).exists():
        if run([sys.executable, "-m", "venv", VLLM_ENV]) != 0:
            print("Could not create a venv here. Run install_vllm(into='kernel') instead.")
            return 1
    print("Installing vLLM (several minutes, the output scrolls) ...")
    return run([vpy, "-m", "pip", "install", "--upgrade", "pip", "vllm"])


def _up(port) -> bool:
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start_vllm(m: dict | None) -> None:
    """Start one vLLM server in the background (log in ~/vllm-logs/<name>.log)."""
    if CONFIG["offline"] or not m:
        return
    if _up(m["port"]):
        print(f"{m['name']}: already running on port {m['port']}")
        return
    VLLM_LOGS.mkdir(exist_ok=True)
    log = VLLM_LOGS / f"{m['name']}.log"
    cmd = [CONFIG["vllm_py"], "-m", "vllm.entrypoints.openai.api_server", "--model", m["hf"],
           "--served-model-name", m["name"], "--max-model-len", str(m.get("max_len", 8192)),
           "--gpu-memory-utilization", str(m["mem"]), "--port", str(m["port"])]
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True, env=_env())
    _PROCS[m["name"]] = p
    (VLLM_LOGS / f"{m['name']}.pid").write_text(str(p.pid))
    print(f"{m['name']}: starting (pid {p.pid}), log {log}")


def wait_ready(m: dict | None, timeout_s: int = 2400) -> bool:
    """Block until the server answers. The first start downloads the model (a 7B model is about 15 GB)."""
    if CONFIG["offline"] or not m:
        return True
    log, t0 = VLLM_LOGS / f"{m['name']}.log", time.time()
    while time.time() - t0 < timeout_s:
        if _up(m["port"]):
            print(f"{m['name']}: READY on port {m['port']} after {time.time() - t0:.0f}s")
            return True
        p = _PROCS.get(m["name"])
        if p is not None and p.poll() is not None:
            print(f"{m['name']}: the server stopped (exit {p.returncode}). Last lines of {log}:")
            tail(log, 30)
            return False
        last = log.read_text(errors="replace").strip().splitlines()[-1:] if log.exists() else []
        print(f"  {time.time() - t0:5.0f}s  waiting ... {last[0][:110] if last else ''}", flush=True)
        time.sleep(20)
    print(f"{m['name']}: not ready after {timeout_s}s; see tail('{log}')")
    return False


def stop_vllm(m: dict | None) -> None:
    if not m:
        return
    pid_file = VLLM_LOGS / f"{m['name']}.pid"
    if not pid_file.exists():
        print(f"{m['name']}: no pid file, nothing to stop")
        return
    try:
        os.killpg(int(pid_file.read_text()), signal.SIGTERM)
        print(f"{m['name']}: stopped")
    except ProcessLookupError:
        print(f"{m['name']}: was not running")
    pid_file.unlink()


def servers() -> None:
    if CONFIG["offline"]:
        print("offline rehearsal: no model servers needed")
        return
    for m in (CONFIG["main"], CONFIG["second"]):
        if m:
            print(f"{m['name']:8} port {m['port']}: {'UP' if _up(m['port']) else 'down'}")


def write_env() -> None:
    """Create .env from .env.example and point the compat provider at the vLLM servers."""
    env = ROOT / ".env"
    if not env.exists():
        shutil.copy(ROOT / ".env.example", env)
    text = env.read_text()
    lines = []
    for m, key in ((CONFIG["main"], "COMPAT_BASE_URL"), (CONFIG["second"], None)):
        if m:
            key = key or "COMPAT_BASE_URL_" + "".join(c if c.isalnum() else "_" for c in m["name"]).upper()
            lines.append(f"{key}=http://localhost:{m['port']}/v1")
    lines.append("COMPAT_API_KEY=none")
    new = [ln for ln in lines if not any(row.startswith(ln.split("=")[0] + "=") for row in text.splitlines())]
    if new:
        env.write_text(text.rstrip("\n") + "\n" + "\n".join(new) + "\n")
    print(".env now contains:", *[ln for ln in env.read_text().splitlines() if ln.startswith("COMPAT_")], sep="\n  ")
    print("OK: .env stays on the lab; pack_results() (Phase 7) leaves it out of the download ZIP")


# ------------------------------------------------------------------ app and evidence


def sm(*args, crash_at: str | None = None) -> int:
    """Run the ServiceMate app with the main model, e.g. sm("--customer", "C001", "--say", "hi")."""
    m = model("main")
    says = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--say"]
    print(f"▶ ServiceMate with {m}" + (f", crash at {crash_at}" if crash_at else "")
          + (f": {len(says)} message(s), first: {says[0]!r}" if says else ""), flush=True)
    if CONFIG["offline"] is None:
        print("STOP: no model chosen in this kernel. Run cell 1.1 and cell 2.1 first (after every kernel restart).")
        return 2
    if not CONFIG["offline"] and not _up(CONFIG["main"]["port"]):
        print(f"STOP: the model server {CONFIG['main']['name']} is not answering on port {CONFIG['main']['port']}.\n"
              "Run servers() to check, and cell 2.3 to start it again (it stops when the lab session ends).")
        return 2
    env = {"SERVICEMATE_CRASH_AT": crash_at} if crash_at else None
    t0 = time.time()
    code = run([PY, "-m", "servicemate.app", "--nlu-model", m, "--agent-model", m, *args], env=env, echo=False)
    note = {0: "OK", 99: "the planned crash (expected in 5.2)"}.get(code, "ERROR: read the lines above")
    print(f"exit={code}  ({note}, {time.time() - t0:.0f}s)\n" + "-" * 70, flush=True)
    return code


def smoke() -> None:
    sm("--customer", "C002", "--date", "2026-12-01", "--say", "renew Clean Code")
    print("expected above: a refusal citing the renewal limit and the rule in force since 2026-12-01\n")
    py("-m", "eval.run_suite", "--nlu-model", model("main"), "--agent-model", model("main"),
       "--ids", "T01", "T05", "T21", "T37", "--tag", "smoke")


# ------------------------------------------------------------------ the final run


def _running() -> bool:
    if not RUN_PID.exists() or RUN_EXIT.exists():
        return False
    try:
        os.kill(int(RUN_PID.read_text()), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False


def final_run(confirm: bool = False) -> None:
    """Empty the log and results, then start eval/run_all.sh in the background (Phase 4, once)."""
    if _running():
        print("The final run is already running. Use status() or watch().")
        return
    env = {"NLU": model("main"), "AGENT": model("main")}
    if CONFIG["second"] and not CONFIG["offline"]:
        env.update(ALT_NLU=model("second"), ALT_AGENT=model("second"), JUDGE=model("second"))
    print("This deletes logs/servicemate.jsonl and results/*, then runs eval/run_all.sh with:")
    print("  " + "  ".join(f"{k}={v}" for k, v in env.items()))
    if not confirm:
        print("\nNothing done yet. Re-run the cell as final_run(confirm=True) when the smoke test is clean.")
        return
    (ROOT / "logs" / "servicemate.jsonl").unlink(missing_ok=True)
    for f in (ROOT / "results").glob("*"):
        if f.is_file():
            f.unlink()
    RUN_EXIT.unlink(missing_ok=True)
    p = subprocess.Popen(["bash", "-c", 'bash eval/run_all.sh; echo $? > run_all.exit'], cwd=str(ROOT),
                         stdout=open(RUN_OUT, "w"), stderr=subprocess.STDOUT, start_new_session=True, env=_env(env))
    RUN_PID.write_text(str(p.pid))
    _PROCS["run_all"] = p
    print(f"\nSTARTED at {time.strftime('%H:%M')} (pid {p.pid}). Output goes to run_all.out.")
    print("You may close the tab; come back and run status().")


def _llm_calls() -> int:
    log = ROOT / "logs" / "servicemate.jsonl"
    if not log.exists():
        return 0
    with open(log, errors="replace") as f:
        return sum(1 for ln in f if '"event": "llm_call"' in ln)


def status(n: int = 25) -> str:
    """Print where the final run is: running / finished, LLM calls so far, last lines of run_all.out."""
    if RUN_EXIT.exists():
        code = RUN_EXIT.read_text().strip()
        state = "FINISHED OK" if code == "0" else f"FAILED (exit {code})"
    elif _running():
        mins = (time.time() - RUN_PID.stat().st_mtime) / 60
        state = f"RUNNING for {mins:.0f} min"
    else:
        state = "NOT STARTED" if not RUN_OUT.exists() else "STOPPED (no exit code: the process was killed)"
    calls = _llm_calls()
    expect = "" if CONFIG["offline"] else f" of about {EXPECTED_CALLS:,}"
    print(f"{state} | LLM calls in the log: {calls:,}{expect}\n" + "-" * 70)
    tail(RUN_OUT, n)
    return state


def watch(every_s: int = 60) -> None:
    """Re-print status() until the run ends. Interrupting this cell does NOT stop the run."""
    try:
        while True:
            state = status(8)
            if not state.startswith("RUNNING"):
                break
            time.sleep(every_s)
            print("\n" + "=" * 70)
    except KeyboardInterrupt:
        print("\n[stopped watching; the run continues in the background]")


_LOG_KEYS = ("purpose", "model", "tool", "ok", "error_code", "route", "intent", "passed", "hard", "category",
             "op", "kind", "reason", "latency_ms", "prompt_tokens", "completion_tokens")


def show_log(n: int = 15, event: str | None = None, run_id: str | None = None) -> None:
    """Summarise the last n events of logs/servicemate.jsonl, one line each (no customer text is logged).

    show_log()                       last 15 events of any kind
    show_log(30, event="tool_call")  only tool calls;  also "llm_call", "turn", "guard", "memory", "case_result"
    """
    log = ROOT / "logs" / "servicemate.jsonl"
    if not log.exists():
        print("logs/servicemate.jsonl does not exist yet (nothing has run since the log was emptied)")
        return
    rows = []
    for ln in log.read_text(errors="replace").splitlines():
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if (event is None or e.get("event") == event) and (run_id is None or e.get("run_id") == run_id):
            rows.append(e)
    total = sum(1 for _ in open(log, errors="replace"))
    print(f"logs/servicemate.jsonl: {total:,} events in all; showing the last {min(n, len(rows))}"
          + (f" '{event}'" if event else "") + (f" of run {run_id}" if run_id else "") + "\n" + "-" * 70)
    for e in rows[-n:]:
        when = time.strftime("%H:%M:%S", time.localtime(e.get("ts", 0)))
        rest = " ".join(f"{k}={e[k]}" for k in _LOG_KEYS if k in e and e[k] is not None)
        print(f"{when} {e.get('run_id', ''):24} {e.get('event', ''):12} {e.get('case_id') or '':5} {rest}")


def show_results() -> None:
    """List results/ (newest first) and show report/tables.md, the tables that go into the report."""
    files = sorted((f for f in (ROOT / "results").glob("*") if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)
    print(f"results/: {len(files)} files" + ("" if files else " (empty: the final run has not written anything yet)"))
    for f in files:
        print(f"  {time.strftime('%d %b %H:%M', time.localtime(f.stat().st_mtime))}  {f.stat().st_size:>9,} B  {f.name}")
    tables = ROOT / "report" / "tables.md"
    if not tables.exists():
        print("\nreport/tables.md does not exist yet; it is written at the end of the final run (or by cell 6.1)")
        return
    print(f"\nreport/tables.md, written {time.strftime('%d %b %H:%M', time.localtime(tables.stat().st_mtime))}:")
    try:
        from IPython.display import Markdown, display
        display(Markdown(tables.read_text()))
    except ImportError:
        print(tables.read_text())


SHEET = ROOT / "results" / "rating_sheet.csv"


def _suite_transcript():
    import re
    ts = [f for f in (ROOT / "results").glob("transcript_suite-*.jsonl")
          if re.fullmatch(r"transcript_suite-[0-9a-f]{6}\.jsonl", f.name)]
    return max(ts, key=lambda f: f.stat().st_mtime) if ts else None


def rating_sheet() -> bool:
    """Phase 6, step 1: make sure results/rating_sheet.csv exists and show how far each rater is.

    The final run (eval/run_all.sh) writes the sheet near its end. If the run stopped after the
    main suite, the sheet is made here from that suite's transcript (the same step run_all.sh runs)."""
    if not SHEET.exists():
        t = _suite_transcript()
        if t is None:
            print("results/rating_sheet.csv does not exist, and there is no suite transcript to sample from.\n"
                  "The sheet is written by the final run (Phase 4). Run status() (cell 4.2):\n"
                  "  NOT STARTED -> run cell 4.1 with final_run(confirm=True)\n"
                  "  RUNNING     -> wait for FINISHED OK (cell 4.3), then come back here\n"
                  "  FAILED / STOPPED -> read tail('run_all.out', 60), fix, then run 4.1 again")
            status(15)
            return False
        if RUN_EXIT.exists() and RUN_EXIT.read_text().strip() == "0":
            print("note: the final run finished but no sheet is present (was it deleted?); making it again")
        else:
            print(f"note: the final run has not finished OK (see status()); "
                  "the report numbers must come from a run that is FINISHED OK")
        py("-m", "eval.reply_rating", "sample", "--transcript", t.relative_to(ROOT))
    import csv
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8")))
    print(f"\n{SHEET}  ({len(rows)} replies to rate)")
    for r in ("devA", "devB", "devC", "judge"):
        done = sum(1 for row in rows if row.get(f"{r}_correctness", "").strip())
        if f"{r}_correctness" in (rows[0] if rows else {}):
            print(f"  {r:6} {done:>2}/{len(rows)} rated")
    print("\nTo rate: in the left file browser open the folder results/ (inside the repo folder above), "
          "right-click rating_sheet.csv -> Download.\nFill your own columns in Excel / Sheets, save as CSV "
          "with the SAME name, then Upload it into results/ (replace) and run 6.2.\n"
          "If the browser does not show the repo folder: right-click -> Open With -> Editor, and type the scores there.")
    return True


def rating_score() -> None:
    """Phase 6, step 2: score the filled sheet and rebuild report/tables.md (table T12)."""
    if not SHEET.exists():
        print("no results/rating_sheet.csv yet: run cell 6.1 (rating_sheet()) first")
        return
    py("-m", "eval.reply_rating", "score")
    py("-m", "eval.report_tables")


def compare_single_gpu() -> None:
    """Phase 4b: only one model fits. Swap the main server for the second one and run the comparison."""
    second = CONFIG["second"] or {"name": "qwen3b", "hf": "Qwen/Qwen2.5-3B-Instruct", "port": 8001, "mem": 0.85}
    stop_vllm(CONFIG["main"])
    time.sleep(10)
    CONFIG["second"] = second
    start_vllm(second)
    if not wait_ready(second):
        return
    write_env()
    alt = model("second")
    py("-m", "eval.run_suite", "--nlu-model", alt, "--agent-model", alt, "--tag", "suite-alt", "--quiet")
    py("-m", "eval.reply_rating", "judge", "--model", alt)
    py("-m", "eval.report_tables")


# ------------------------------------------------------------------ reproducibility and download


def env_record() -> None:
    """Write results/environment.txt: GPU, Python, vLLM/torch versions, the run header from the log."""
    out = []

    def cap(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
        except FileNotFoundError:
            return f"({cmd[0]} not available)"
    out.append(cap(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"]))
    out.append(f"Python {sys.version.split()[0]}")
    try:
        from servicemate.logger import code_fingerprint
        out.append(f"code fingerprint (servicemate, eval, prompts, data) {code_fingerprint()}")
    except Exception:
        pass
    vpy = CONFIG["vllm_py"]
    if Path(vpy).exists():
        out += [ln for ln in cap([vpy, "-m", "pip", "show", "vllm", "torch"]).splitlines()
                if ln.startswith(("Name", "Version"))]
    log = ROOT / "logs" / "servicemate.jsonl"
    if log.exists():
        with open(log) as f:
            out.append("\n".join(json.dumps(json.loads(f.readline()), indent=4).splitlines()[:60]))
    (ROOT / "results" / "environment.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


_PACK_SKIP_DIRS = {"runtime", "dist", "__pycache__", ".ipynb_checkpoints", ".git"}
_PACK_SKIP_FILES = {".env", "run_all.pid", ".DS_Store"}


def pack_results(name: str | None = None) -> Path:
    """Phase 7: ZIP the whole folder (code + unedited log + results + report tables) for download.

    .env (server addresses / keys), runtime/ (SQLite scratch) and caches are left out."""
    stamp = time.strftime("%Y%m%d-%H%M")
    out = ROOT.parent / (name or f"servicemate_after_lab_{stamp}.zip")
    import zipfile
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or _PACK_SKIP_DIRS & set(rel.parts) or p.name in _PACK_SKIP_FILES:
                continue
            z.write(p, Path(ROOT.name) / rel)
            n += 1
    with zipfile.ZipFile(out) as z:
        leaked = [i for i in z.namelist() if i.endswith("/.env")]
    assert not leaked, f".env got into the ZIP: {leaked}"
    print(f"wrote {out}  ({n} files, {out.stat().st_size / 1e6:.1f} MB; no .env inside)")
    print("Download it: in the file browser go to that folder, right-click the ZIP -> Download.")
    return out


try:                                                # helpers print their own output; don't echo return codes
    get_ipython().ast_node_interactivity = "none"   # noqa: F821  (defined inside Jupyter only)
except NameError:
    pass
try:
    sys.path.insert(0, str(ROOT))
    from servicemate.logger import code_fingerprint
    _sha = code_fingerprint()
except Exception:                                   # an old copy without code_fingerprint
    _sha = "n/a"
print(f"lab helpers loaded; repo = {ROOT}; code fingerprint {_sha}")
