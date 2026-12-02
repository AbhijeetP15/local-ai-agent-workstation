"""Create a fresh workspace from ``sample_workspace/``: docs, notes and a small Git repo."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_workspace"

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "Workstation Demo",
    "GIT_AUTHOR_EMAIL": "demo@example.com",
    "GIT_COMMITTER_NAME": "Workstation Demo",
    "GIT_COMMITTER_EMAIL": "demo@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}

# Commits replayed into project/ so git_log has history to show.
_HISTORY = [
    ("2026-10-01T10:00:00", ["README.md", "conftest.py", "src/__init__.py"], "Initial commit: project skeleton"),
    ("2026-10-03T14:20:00", ["src/inventory.py"], "Add inventory module with stock tracking"),
    ("2026-10-07T09:45:00", ["tests/test_inventory.py"], "Add unit tests for inventory"),
    ("2026-10-12T16:05:00", ["src/pricing.py"], "Add pricing with bulk discounts"),
]


def _git(repo: Path, *args: str, date: str | None = None) -> None:
    env = {**os.environ, **_GIT_ENV}
    if date:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def seed_workspace(dest: Path, reset: bool = False) -> Path:
    dest = Path(dest)
    if dest.exists() and reset:
        shutil.rmtree(dest)
    if dest.exists() and any(dest.iterdir()):
        return dest
    shutil.copytree(SAMPLE_DIR, dest, dirs_exist_ok=True)
    project = dest / "project"
    _git(project, "init", "-q", "-b", "main")
    for date, paths, message in _HISTORY:
        _git(project, "add", *paths)
        _git(project, "commit", "-q", "-m", message, date=date)
    # Leave one uncommitted change so git_status / git_diff have something to show.
    pricing = project / "src" / "pricing.py"
    pricing.write_text(pricing.read_text() + _UNCOMMITTED_CHANGE)
    return dest


_UNCOMMITTED_CHANGE = '''

def apply_coupon(total: float, code: str) -> float:
    """Apply a coupon code. TODO: move codes to config."""
    codes = {"WELCOME10": 0.10, "VIP20": 0.20}
    return round(total * (1 - codes.get(code.upper(), 0.0)), 2)
'''
