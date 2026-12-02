"""Read-only Git tools. Commands are built from fixed argument lists, never a shell string."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .sandbox import resolve_in_workspace


class GitError(RuntimeError):
    pass


def _git(repo: Path, *args: str, max_chars: int = 8_000) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "--no-pager", *args],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except FileNotFoundError as exc:  # git binary missing
        raise GitError("git is not installed") from exc
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    out = proc.stdout.strip()
    return out[:max_chars] + ("\n... [truncated]" if len(out) > max_chars else "")


def _repo(root: Path, repo_path: str) -> Path:
    repo = resolve_in_workspace(root, repo_path or ".")
    if not repo.is_dir():
        raise GitError(f"No such directory: {repo_path}")
    return repo


def git_status(root: Path, repo_path: str = ".") -> str:
    out = _git(_repo(root, repo_path), "status", "--short", "--branch")
    return out or "Working tree clean"


def git_log(root: Path, repo_path: str = ".", max_count: int = 10) -> str:
    max_count = max(1, min(int(max_count), 50))
    return _git(
        _repo(root, repo_path),
        "log",
        f"--max-count={max_count}",
        "--date=short",
        "--pretty=format:%h %ad %an: %s",
    )


def _pathspec(root: Path, repo: Path, repo_path: str, file: str) -> str:
    """Accept a path relative to the repo, relative to the workspace, or a bare file name."""
    prefix = (repo_path or ".").strip("/").removeprefix("./") + "/"
    if prefix != "./" and file.startswith(prefix):
        file = file[len(prefix) :]
    resolve_in_workspace(root, Path(repo_path or ".") / file)  # still must stay inside the workspace
    if (repo / file).exists() or "/" in file:
        return file
    return f"*{Path(file).name}"  # bare name such as "pricing.py": match it in any folder


def git_diff(root: Path, repo_path: str = ".", file: str = "", staged: bool = False) -> str:
    repo = _repo(root, repo_path)
    args = ["diff", "--stat", "--patch"]
    if staged:
        args.append("--cached")
    if file:
        args += ["--", _pathspec(root, repo, repo_path, file)]
    return _git(repo, *args) or "No changes"
