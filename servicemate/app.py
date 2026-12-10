"""Command-line chat (owner: Dev A, lead).

  python -m servicemate.app --customer C001 --date 2026-11-20
  python -m servicemate.app --customer C001 --date 2026-12-01 --script demo.txt
  python -m servicemate.app --reset-db             # restore seed data, wipe memory/state

In-chat commands: /state  /memory  /quit
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

from .config import Settings
from .library import db
from .logger import EventLog
from .manager import Manager
from .privacy import what_do_you_remember


def main(argv=None) -> int:
    sys.stdout.reconfigure(line_buffering=True)   # crash test (os._exit) must not lose printed lines
    ap = argparse.ArgumentParser(description="ServiceMate library assistant")
    ap.add_argument("--customer", default="C001", help="authenticated member id (set by login, not by the model)")
    ap.add_argument("--date", default="2026-11-20", help="session date YYYY-MM-DD")
    ap.add_argument("--nlu-model")
    ap.add_argument("--agent-model")
    ap.add_argument("--agent-mode", choices=["react", "baseline"])
    ap.add_argument("--prompt-version")
    ap.add_argument("--script", help="file with one customer message per line")
    ap.add_argument("--say", action="append", help="customer message (repeatable)")
    ap.add_argument("--reset-db", action="store_true")
    ap.add_argument("--quiet-log", action="store_true")
    a = ap.parse_args(argv)
    s = Settings.from_env(nlu_model=a.nlu_model, agent_model=a.agent_model,
                          agent_mode=a.agent_mode, prompt_version=a.prompt_version)
    if a.reset_db:
        db.reset(s.runtime_dir / "library.db")
        for p in ("memory.db",):
            (s.runtime_dir / p).unlink(missing_ok=True)
        shutil.rmtree(s.runtime_dir / "state", ignore_errors=True)
        print("Reset library data, memory and saved state.")
        if not (a.script or a.say):
            return 0
    log = EventLog(s.log_path)
    log.run_header(s, sys.argv)
    m = Manager(a.customer, a.date, s, log)
    print(f"[ServiceMate | member {a.customer} | session {a.date} | nlu={s.nlu_model} agent={s.agent_model}"
          f" | {'resumed' if m.st.resumed else 'new session'}]")
    lines = a.say or []
    if a.script:
        lines += [l.rstrip("\n") for l in open(a.script, encoding="utf-8") if l.strip()]
    interactive = not lines
    while True:
        if interactive:
            try:
                text = input("you> ").strip()
            except EOFError:
                break
        else:
            if not lines:
                break
            text = lines.pop(0)
            print(f"you> {text}")
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/state":
            print(m.st.to_json())
            continue
        if text == "/memory":
            print(what_do_you_remember(m.memory, a.customer))
            continue
        r = m.handle(text)
        print(f"bot> {r.reply}")
        print(f"     [route={r.route} tools={[t['tool'] for t in r.tools]} "
              f"dry_runs={[(t['tool'], t['error_code'] or 'ok') for t in r.proposals]} llm_calls={r.llm_calls} "
              f"tokens={r.prompt_tokens}+{r.completion_tokens}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
