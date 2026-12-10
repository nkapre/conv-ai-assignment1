from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from servicemate.config import Settings
from servicemate.library import db
from servicemate.library.tools import ToolContext, ToolRegistry
from servicemate.logger import NullLog


def tmp_runtime() -> Path:
    return Path(tempfile.mkdtemp(prefix="sm_test_"))


def registry(customer="C001", date="2026-11-20", rt: Path | None = None, sid="s1"):
    rt = rt or tmp_runtime()
    db.reset(rt / "library.db")
    return ToolRegistry(ToolContext(customer, date, rt / "library.db", sid, NullLog())), rt


def settings(rt: Path, **kw) -> Settings:
    return Settings(**{**Settings().__dict__, "runtime_dir": rt, "log_path": rt / "log.jsonl", **kw})


def cleanup(rt: Path):
    shutil.rmtree(rt, ignore_errors=True)
