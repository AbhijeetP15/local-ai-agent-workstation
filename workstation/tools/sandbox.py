"""Path sandboxing: every tool resolves user-supplied paths through here."""

from __future__ import annotations

from pathlib import Path


class SandboxError(ValueError):
    """Raised when a tool tries to touch something outside the workspace."""


def resolve_in_workspace(root: Path, relative: str | Path) -> Path:
    """Resolve ``relative`` inside ``root`` and refuse anything that escapes it.

    Blocks ``../`` traversal, absolute paths and symlinks pointing outside the
    workspace, because the check runs on the fully resolved path.
    """
    if Path(relative).is_absolute():
        raise SandboxError(f"Use a path relative to the workspace, not '{relative}'")
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise SandboxError(f"Path '{relative}' is outside the workspace")
    if ".git" in candidate.relative_to(root).parts:
        raise SandboxError("Direct access to .git internals is not allowed; use the git tools")
    return candidate


def display_path(root: Path, path: Path) -> str:
    return path.resolve().relative_to(Path(root).resolve()).as_posix()
