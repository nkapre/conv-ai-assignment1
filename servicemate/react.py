"""Own ReAct loop (owner: Dev A, lead) — Task 3(b).

Each step the LLM returns ONE JSON object:
    {"thought": "...", "action": {"tool": "<name>", "args": {...}}}
or  {"thought": "...", "final_answer": "..."}

The loop (not the LLM) enforces:
  * Mutating tools are never executed here. The loop calls registry.propose()
    (validate + dry run). A failed dry run becomes an observation the model
    adapts to; a good one pauses the task with status needs_confirmation.
    The manager executes it only after the customer says yes.
  * Stop rules: final answer | max_react_steps | the same call repeated
    twice (REPEATED_CALL observation first, then stop) | invalid JSON twice.
  * Every step is checkpointed (task lives in ConversationState), so after a
    crash the task resumes from the saved scratchpad, not from scratch.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .budget import Section, fit
from .library.rules import rules_block
from .render import summarize_task
from .validation import extract_json


@dataclass
class AgentResult:
    status: str                 # final | needs_confirmation | stopped
    reply: str | None
    proposal: object
    task: dict
    outcomes: list = field(default_factory=list)


def new_task(requests: list) -> dict:
    return {"requests": requests, "scratch": [], "steps": 0, "status": "running",
            "invalid": 0, "repeats": 0, "pending_action": None}


def _scratch_text(scratch: list) -> str:
    lines = []
    for s in scratch:
        a = s.get("action")
        lines.append(f"Step {s['step']}: thought: {s.get('thought', '')}")
        if a:
            lines.append(f"  action: {json.dumps(a, ensure_ascii=False)}")
        lines.append(f"  observation: {json.dumps(s.get('observation'), ensure_ascii=False, default=str)[:900]}")
    return "\n".join(lines) or "(no steps yet)"


def build_messages(task, *, registry, settings, session_date, system_prompt, memory_text,
                   summary_text, history_text, log):
    react_rules = (settings.prompts_dir / "react.md").read_text(encoding="utf-8")
    tools = json.dumps(registry.schemas(), ensure_ascii=False)
    sections = [
        Section("system", 0, system_prompt + "\n\n" + react_rules.replace("{{TOOLS}}", tools), False),
        Section("rules", 0, rules_block(session_date), False),
        Section("state", 0, "Requests to complete (customer id is set by the system):\n" +
                json.dumps(task["requests"], ensure_ascii=False), False),
        Section("scratch", 1, "Steps so far:\n" + _scratch_text(task["scratch"]), True),
        Section("memory", 2, memory_text, True),
        Section("summary", 3, summary_text, True),
        Section("history", 4, history_text, True),
    ]
    sys_text, user_text = fit(sections, settings, log, purpose="react")
    return [{"role": "system", "content": sys_text},
            {"role": "user", "content": user_text + "\n\nReturn the next JSON object."}]


def run(task: dict, *, llm, registry, settings, log, session_date, system_prompt,
        memory_text="", summary_text="", history_text="", checkpoint=None) -> AgentResult:
    task["status"] = "running"
    while task["steps"] < settings.max_react_steps:
        msgs = build_messages(task, registry=registry, settings=settings, session_date=session_date,
                              system_prompt=system_prompt, memory_text=memory_text,
                              summary_text=summary_text, history_text=history_text, log=log)
        resp = llm.complete(msgs, purpose="react", temperature=settings.react_temperature,
                            max_tokens=300, json_mode=True, use_cache=settings.use_cache,
                            meta={"requests": task["requests"], "scratch": task["scratch"]})
        try:
            out = extract_json(resp.text)
            if not isinstance(out, dict) or not ("final_answer" in out or
                                                 isinstance(out.get("action"), dict)):
                raise ValueError("needs 'action' object or 'final_answer'")
        except ValueError as e:
            task["invalid"] += 1
            log.emit("react_step", agent="react", step=task["steps"] + 1, invalid=True, error=str(e)[:200])
            if task["invalid"] >= 2:
                return _stop(task, "invalid_output", log)
            task["scratch"].append({"step": task["steps"] + 1, "thought": "(invalid output)",
                                    "action": None, "observation": {
                                        "ok": False, "error_code": "INVALID_OUTPUT",
                                        "message": f"Your last reply was not valid: {e}. Reply with one JSON object."}})
            task["steps"] += 1
            continue
        thought = str(out.get("thought", ""))[:400]
        if "final_answer" in out:
            task["status"] = "done"
            log.emit("react_step", agent="react", step=task["steps"] + 1, final=True,
                     thought_chars=len(thought))
            return AgentResult("final", str(out["final_answer"]), None, task)
        tool = out["action"].get("tool")
        args = out["action"].get("args") or {}
        if any((s.get("action") or {}) == {"tool": tool, "args": args} for s in task["scratch"]):
            task["repeats"] += 1
            obs = {"ok": False, "error_code": "REPEATED_CALL",
                   "message": "You already made exactly this call; use its observation above or give a final answer."}
            if task["repeats"] >= 2:
                return _stop(task, "repeated_call", log)
        elif registry.is_mutating(tool):
            prop = registry.propose(tool, args)
            if hasattr(prop, "token"):
                task["pending_action"] = {"tool": tool, "args": args, "thought": thought}
                task["status"] = "awaiting_confirmation"
                log.emit("react_step", agent="react", step=task["steps"] + 1, tool=tool,
                         proposal=True)
                if checkpoint:
                    checkpoint()
                return AgentResult("needs_confirmation", None, prop, task)
            obs = prop
        else:
            obs = registry.call(tool, args)
        task["scratch"].append({"step": task["steps"] + 1, "thought": thought,
                                "action": {"tool": tool, "args": args}, "observation": obs})
        task["steps"] += 1
        log.emit("react_step", agent="react", step=task["steps"], tool=tool,
                 ok=bool(obs.get("ok")), error_code=obs.get("error_code"), thought_chars=len(thought))
        if checkpoint:
            checkpoint()
    return _stop(task, "max_steps", log)


def _stop(task, reason, log) -> AgentResult:
    from .baseline import plan_next
    task["status"] = "stopped"
    log.emit("react_stop", reason=reason, steps=task["steps"])
    # Honest partial answer built only from real observations.
    partial = plan_next(task["requests"], task["scratch"], adaptive=True)
    done = [o for o in partial.get("outcomes", [])] if partial["type"] == "final" else []
    text = summarize_task(done) if done else ""
    return AgentResult("stopped", (text + " " if text else "") +
                       "I could not finish everything in this request; nothing else was changed. "
                       "Could you rephrase or try one request at a time?", None, task)


def record_outcome(task: dict, observation: dict) -> None:
    """Called by the manager after the customer answers a confirmation."""
    pa = task.get("pending_action")
    if not pa:
        return
    task["scratch"].append({"step": task["steps"] + 1, "thought": pa.get("thought", ""),
                            "action": {"tool": pa["tool"], "args": pa["args"]},
                            "observation": observation})
    task["steps"] += 1
    task["pending_action"] = None
    task["status"] = "running"
