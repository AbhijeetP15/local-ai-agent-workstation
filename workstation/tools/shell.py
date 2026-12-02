"""Shell command tool.

Commands run with ``shell=False`` (no pipes, redirects or ``&&``), inside the
workspace, with a timeout. In demo mode only an allowlist of harmless programs
can run. In every mode the agent graph requires human approval first.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

DEMO_ALLOWLIST = {"ls", "cat", "wc", "head", "tail", "grep", "echo", "pwd", "python", "pytest", "git"}
DEMO_GIT_SUBCOMMANDS = {"status", "log", "diff", "show", "branch"}
SHELL_METACHARACTERS = set("|&;<>$`")


class ShellPolicyError(PermissionError):
    pass


def check_command(argv: list[str], demo_mode: bool) -> None:
    if not argv:
        raise ShellPolicyError("Empty command")
    if any(ch in token for token in argv for ch in SHELL_METACHARACTERS):
        raise ShellPolicyError("Pipes, redirects and command chaining are not supported")
    if not demo_mode:
        return
    program = Path(argv[0]).name
    if program not in DEMO_ALLOWLIST:
        raise ShellPolicyError(f"'{program}' is not allowed in demo mode. Allowed: {sorted(DEMO_ALLOWLIST)}")
    if program == "git" and (len(argv) < 2 or argv[1] not in DEMO_GIT_SUBCOMMANDS):
        raise ShellPolicyError(
            f"Only read-only git subcommands are allowed in demo mode: {sorted(DEMO_GIT_SUBCOMMANDS)}"
        )
    if program == "python" and not (argv[1:] == ["--version"] or argv[1:3] == ["-m", "pytest"]):
        raise ShellPolicyError("In demo mode python may only run '--version' or '-m pytest'")
    for token in argv[1:]:
        if token.startswith("/") or ".." in Path(token).parts:
            raise ShellPolicyError("Arguments must be relative paths inside the workspace")


def run_shell(root: Path, command: str, demo_mode: bool = False, timeout: int = 30) -> str:
    argv = shlex.split(command)
    check_command(argv, demo_mode)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(root), "LANG": "C.UTF-8"}
    try:
        proc = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=timeout, env=env, check=False)
    except FileNotFoundError:
        return f"exit code 127\ncommand not found: {argv[0]}"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s"
    output = (proc.stdout + proc.stderr).strip()
    if len(output) > 6_000:
        output = output[:6_000] + "\n... [truncated]"
    return f"exit code {proc.returncode}\n{output}"
