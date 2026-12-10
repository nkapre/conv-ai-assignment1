"""Central settings for ServiceMate (owner: Dev B).

Every tunable that the report discusses lives here so that a run can be
reproduced from its logged `settings` snapshot (see logger.run_header).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (no python-dotenv dependency). Existing env wins."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# USD per 1M tokens (input, output). Verify on the provider's pricing page
# before the final run and record the date in the report (Task 5c).
PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "groq:llama-3.1-8b-instant": (0.05, 0.08),
    "groq:llama-3.3-70b-versatile": (0.59, 0.79),
    "openai:gpt-4o-mini": (0.15, 0.60),
    "openai:gpt-4.1-mini": (0.40, 1.60),
    "anthropic:claude-haiku-4-5": (1.00, 5.00),
    # Local models cost nothing per token; report hardware time instead.
    "ollama:*": (0.0, 0.0),
}

USD_TO_INR = 84.0


@dataclass
class Settings:
    # --- paths -----------------------------------------------------------
    data_dir: Path = ROOT / "data"
    runtime_dir: Path = ROOT / "runtime"          # sqlite DBs + state (gitignored)
    log_path: Path = ROOT / "logs" / "servicemate.jsonl"
    prompts_dir: Path = ROOT / "prompts"

    # --- models (Task 5) -------------------------------------------------
    nlu_model: str = "mock"        # model used to understand each turn
    agent_model: str = "mock"      # model used for ReAct steps + replies

    # --- prompting (Task 2) ----------------------------------------------
    prompt_version: str = "v2"     # prompts/system_<v>.md
    nlu_mode: str = "few_shot"     # zero_shot | few_shot
    nlu_temperature: float = 0.0
    react_temperature: float = 0.0
    reply_temperature: float = 0.3
    max_nlu_retries: int = 1       # re-prompts before rule-based fallback

    # --- agent (Task 3) --------------------------------------------------
    agent_mode: str = "react"      # react | baseline
    max_react_steps: int = 6

    # --- memory + budget (Task 4) -----------------------------------------
    stm_strategy: str = "summary_window"   # full | window | summary_window
    window_turns: int = 4
    memory_rank: str = "hybrid"            # hybrid | recency | relevance
    memory_top_k: int = 5
    context_budget: int = 4096
    reply_reserve: int = 512
    budget_strategy: str = "priority"      # priority | fifo

    # --- optimisation (Task 5b) -------------------------------------------
    use_cache: bool = True          # exact-match LLM response cache
    fast_path: bool = True          # skip the LLM for yes/no confirmations
    briefing: bool = True           # own improvement (Task 6b): session-start briefing

    extra: dict = field(default_factory=dict)

    def snapshot(self) -> dict:
        out = asdict(self)
        for k, v in out.items():
            if isinstance(v, Path):
                out[k] = str(v.relative_to(ROOT)) if str(v).startswith(str(ROOT)) else str(v)
        return out

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        load_env()
        s = cls()
        for name in ("nlu_model", "agent_model", "prompt_version", "nlu_mode",
                     "agent_mode", "stm_strategy", "memory_rank", "budget_strategy"):
            env = os.environ.get("SERVICEMATE_" + name.upper())
            if env:
                setattr(s, name, env)
        if os.environ.get("SERVICEMATE_RUNTIME_DIR"):
            s.runtime_dir = Path(os.environ["SERVICEMATE_RUNTIME_DIR"])
        if os.environ.get("SERVICEMATE_LOG_PATH"):
            s.log_path = Path(os.environ["SERVICEMATE_LOG_PATH"])
        for k, v in overrides.items():
            if v is not None:
                setattr(s, k, v)
        s.runtime_dir.mkdir(parents=True, exist_ok=True)
        s.log_path.parent.mkdir(parents=True, exist_ok=True)
        return s


def price_for(model: str) -> tuple[float, float]:
    if model in PRICING_USD_PER_MTOK:
        return PRICING_USD_PER_MTOK[model]
    provider = model.split(":", 1)[0]
    return PRICING_USD_PER_MTOK.get(provider + ":*", (0.0, 0.0))
