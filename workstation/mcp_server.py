"""The workstation's MCP server, built with FastMCP.

It exposes file search, Git, notes, document search (RAG) and a guarded shell as
MCP tools. Each tool is annotated: read-only tools carry ``readOnlyHint=True``;
anything that writes or executes does not, and the agent graph uses that
annotation to decide which calls need human approval.

The same server is used two ways:

* in-process by the agent graph, through FastMCP's in-memory MCP transport;
* standalone over stdio, so any MCP client (Claude Desktop, MCP Inspector,
  Cursor...) can use it:  ``python -m workstation.mcp_server``
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

from .config import Settings, get_settings
from .rag import KnowledgeBase
from .tools import files, git_tools, notes, shell
from .tools.sandbox import SandboxError

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False)
EXECUTES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)

EXPECTED_ERRORS = (
    SandboxError,
    FileNotFoundError,
    ValueError,
    git_tools.GitError,
    shell.ShellPolicyError,
)


class _Context:
    """Lazily creates the knowledge base so the server starts fast."""

    def __init__(self, settings: Settings, kb: KnowledgeBase | None):
        self.settings = settings
        self.root = Path(settings.workspace_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._kb = kb

    @cached_property
    def kb(self) -> KnowledgeBase:
        if self._kb is not None:
            return self._kb
        kb = KnowledgeBase(self.settings.chroma_dir)
        if kb.collection.count() == 0:
            kb.ingest_directory(self.root)
        return kb


def _dump(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, indent=2)


def build_server(settings: Settings | None = None, kb: KnowledgeBase | None = None) -> FastMCP:
    ctx = _Context(settings or get_settings(), kb)
    mcp = FastMCP(
        "local-ai-agent-workstation",
        instructions="File search, Git, notes and document Q&A tools for a sandboxed workspace.",
    )

    def guarded(fn, *args, **kwargs) -> str:
        try:
            return _dump(fn(*args, **kwargs))
        except EXPECTED_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    # ----- files -------------------------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"files"})
    def search_files(query: str, pattern: str = "*") -> str:
        """Search workspace file names and contents for a text query. Optional glob `pattern` such as '*.py'."""
        return guarded(files.search_files, ctx.root, query, pattern)

    @mcp.tool(annotations=READ_ONLY, tags={"files"})
    def list_files(pattern: str = "*") -> str:
        """List files in the workspace, optionally filtered by a glob pattern such as 'docs/*.md'."""
        return guarded(files.list_files, ctx.root, pattern)

    @mcp.tool(annotations=READ_ONLY, tags={"files"})
    def read_file(path: str) -> str:
        """Read a text file from the workspace. `path` is relative to the workspace root."""
        return guarded(files.read_file, ctx.root, path)

    @mcp.tool(annotations=WRITES, tags={"files"})
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file in the workspace. Requires human approval."""
        return guarded(files.write_file, ctx.root, path, content, ctx.settings.max_write_bytes)

    # ----- git ---------------------------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"git"})
    def git_status(repo_path: str = "project") -> str:
        """Show the branch and changed files of a Git repository in the workspace."""
        return guarded(git_tools.git_status, ctx.root, repo_path)

    @mcp.tool(annotations=READ_ONLY, tags={"git"})
    def git_log(repo_path: str = "project", max_count: int = 10) -> str:
        """Show recent commits (hash, date, author, message) of a Git repository in the workspace."""
        return guarded(git_tools.git_log, ctx.root, repo_path, max_count)

    @mcp.tool(annotations=READ_ONLY, tags={"git"})
    def git_diff(repo_path: str = "project", file: str = "", staged: bool = False) -> str:
        """Show uncommitted changes in a Git repository, optionally for a single file."""
        return guarded(git_tools.git_diff, ctx.root, repo_path, file, staged)

    # ----- notes -------------------------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"notes"})
    def list_notes() -> str:
        """List saved notes with their titles."""
        return guarded(notes.list_notes, ctx.root)

    @mcp.tool(annotations=READ_ONLY, tags={"notes"})
    def search_notes(query: str) -> str:
        """Search saved notes for a text query."""
        return guarded(notes.search_notes, ctx.root, query)

    @mcp.tool(annotations=WRITES, tags={"notes"})
    def add_note(title: str, body: str) -> str:
        """Save a markdown note (appends if a note with this title exists). Requires human approval."""
        return guarded(notes.add_note, ctx.root, title, body)

    # ----- documents (RAG) ---------------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"rag"})
    def search_documents(query: str, k: int = 4) -> str:
        """Semantic search over the indexed documents in workspace/docs. Returns the most relevant passages with their source file."""
        k = max(1, min(int(k), 8))
        return guarded(ctx.kb.query, query, k)

    # ----- shell -------------------------------------------------------------
    @mcp.tool(annotations=EXECUTES, tags={"shell"})
    def run_shell(command: str) -> str:
        """Run a single command (no pipes or redirects) in the workspace and return its output. Requires human approval."""
        return guarded(shell.run_shell, ctx.root, command, ctx.settings.demo_mode)

    return mcp


if __name__ == "__main__":  # pragma: no cover - exercised by the stdio integration test
    build_server().run()
