"""File search, read and write tools. Pure functions so they are easy to test."""

from __future__ import annotations

import fnmatch
from pathlib import Path

from .sandbox import SandboxError, display_path, resolve_in_workspace

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".chroma"}
TEXT_SUFFIXES = {
    ".md",
    ".txt",
    ".py",
    ".js",
    ".ts",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".csv",
    ".html",
    ".css",
    ".sh",
    ".rst",
}


def _iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and not any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            yield path


def list_files(root: Path, pattern: str = "*") -> list[str]:
    """List workspace files whose relative path matches a glob pattern."""
    root = Path(root)
    return [
        display_path(root, p)
        for p in _iter_files(root)
        if fnmatch.fnmatch(display_path(root, p), pattern) or fnmatch.fnmatch(p.name, pattern)
    ]


def search_files(root: Path, query: str, pattern: str = "*", max_results: int = 20) -> list[dict]:
    """Case-insensitive search over file names and text content.

    Returns ``{"path", "line", "text"}`` hits; ``line`` is 0 for a file-name match.
    """
    root = Path(root)
    needle = query.lower().strip()
    if not needle:
        raise ValueError("query must not be empty")
    hits: list[dict] = []
    for path in _iter_files(root):
        rel = display_path(root, path)
        if not (fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern)):
            continue
        if needle in path.name.lower():
            hits.append({"path": rel, "line": 0, "text": "(file name match)"})
        if path.suffix.lower() in TEXT_SUFFIXES:
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for number, line in enumerate(lines, start=1):
                if needle in line.lower():
                    hits.append({"path": rel, "line": number, "text": line.strip()[:200]})
                    if len(hits) >= max_results:
                        return hits
        if len(hits) >= max_results:
            break
    return hits


def read_file(root: Path, path: str, max_chars: int = 12_000) -> str:
    target = resolve_in_workspace(root, path)
    if not target.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... [truncated, {len(text) - max_chars} more characters]"
    return text


def write_file(root: Path, path: str, content: str, max_bytes: int = 50_000) -> str:
    """Create or overwrite a text file inside the workspace."""
    if len(content.encode("utf-8")) > max_bytes:
        raise ValueError(f"Refusing to write more than {max_bytes} bytes")
    target = resolve_in_workspace(root, path)
    if target.is_dir():
        raise SandboxError(f"'{path}' is a directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    target.write_text(content, encoding="utf-8")
    verb = "Updated" if existed else "Created"
    return f"{verb} {display_path(root, target)} ({len(content)} characters)"
