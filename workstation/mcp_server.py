"""The workstation's MCP server, built with FastMCP.

It exposes web research, email, calendar, local documents (RAG), files and notes as MCP tools.
Each tool is annotated: read-only tools carry ``readOnlyHint=True``; anything that sends,
writes or changes something does not, and the agent graph uses that annotation to decide
which calls need human approval.

The same server is used two ways:

* in-process by the agent graph, through FastMCP's in-memory MCP transport;
* standalone over stdio, so any MCP client (Claude Desktop, MCP Inspector,
  Cursor...) can use it:  ``python -m workstation.mcp_server``
"""

from __future__ import annotations

import json
from datetime import timedelta
from functools import cached_property
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

from .config import Settings, get_settings
from .rag import KnowledgeBase
from .tools import calendar as cal
from .tools import files, mail, notes, web
from .tools.sandbox import SandboxError

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False)
READ_WEB = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False)
SENDS = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)
DELETES = ToolAnnotations(read_only_hint=False, destructive_hint=True)

EXPECTED_ERRORS = (
    SandboxError,
    FileNotFoundError,
    ValueError,  # includes MailError and CalendarError
    web.WebError,
)


class _Context:
    """Creates the knowledge base and service backends lazily so the server starts fast."""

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

    @cached_property
    def web(self) -> web.WebBackend:
        if self.settings.web_mode == "fixture":
            return web.FixtureWeb(self.settings.web_fixture)
        return web.LiveWeb()

    @cached_property
    def _google_creds(self):
        from .google_auth import load_credentials

        return load_credentials(self.settings.google_token_file)

    @cached_property
    def mail(self) -> mail.MailBackend:
        if self.settings.google_mode == "live":
            return mail.GmailMail(self._google_creds)
        return mail.SandboxMail(self.root)

    @cached_property
    def calendar(self) -> cal.CalendarBackend:
        if self.settings.google_mode == "live":
            return cal.GoogleCalendar(self._google_creds, self.settings.timezone)
        return cal.SandboxCalendar(self.root)


def _dump(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, indent=2)


def build_server(settings: Settings | None = None, kb: KnowledgeBase | None = None) -> FastMCP:
    ctx = _Context(settings or get_settings(), kb)
    mcp = FastMCP(
        "local-ai-agent-workstation",
        instructions="Web research, email, calendar, document search, files and notes for one user.",
    )

    def guarded(fn, *args, **kwargs) -> str:
        try:
            return _dump(fn(*args, **kwargs))
        except EXPECTED_ERRORS as exc:
            raise ToolError(str(exc)) from exc

    # ----- web research --------------------------------------------------------
    @mcp.tool(annotations=READ_WEB, tags={"web"})
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the web (DuckDuckGo). Returns titles, URLs and snippets. Open pages with fetch_page."""
        return guarded(lambda: ctx.web.search(query, max(1, min(int(max_results), 8))))

    @mcp.tool(annotations=READ_WEB, tags={"web"})
    def fetch_page(url: str) -> str:
        """Download a web page and return its readable text, to verify facts and cite it."""
        return guarded(lambda: ctx.web.fetch(url))

    # ----- email ---------------------------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"mail"})
    def search_emails(query: str = "", max_results: int = 10) -> str:
        """Search the inbox (empty query = latest). Returns id, sender, subject, date and a snippet."""
        return guarded(lambda: ctx.mail.search(query, max(1, min(int(max_results), 25))))

    @mcp.tool(annotations=READ_ONLY, tags={"mail"})
    def read_email(message_id: str) -> str:
        """Read one email in full by its id (from search_emails)."""
        return guarded(lambda: ctx.mail.read(message_id))

    @mcp.tool(annotations=SENDS, tags={"mail"})
    def send_email(to: str, subject: str, body: str) -> str:
        """Send an email. `to` is one address or a comma-separated list. Requires human approval."""
        return guarded(lambda: ctx.mail.send(to, subject, body))

    # ----- calendar ------------------------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"calendar"})
    def list_events(start_date: str = "", end_date: str = "") -> str:
        """List calendar events between two dates (YYYY-MM-DD, inclusive). Defaults to the next 7 days."""

        def run():
            start = cal.parse_day(start_date) if start_date else ctx.settings.now().date()
            end = cal.parse_day(end_date) if end_date else start + timedelta(days=6)
            if end < start or (end - start).days > 62:
                raise cal.CalendarError("Use a range of at most 62 days with end_date >= start_date")
            return ctx.calendar.list_events(start, end)

        return guarded(run)

    @mcp.tool(annotations=READ_ONLY, tags={"calendar"})
    def find_free_slots(day: str, duration_minutes: int = 30) -> str:
        """Find free time on a day (YYYY-MM-DD) between 09:00 and 17:00 for a meeting of the given length."""
        return guarded(lambda: cal.find_free_slots(ctx.calendar, cal.parse_day(day), int(duration_minutes)))

    @mcp.tool(annotations=WRITES, tags={"calendar"})
    def create_event(title: str, start: str, end: str, attendees: str = "", description: str = "") -> str:
        """Create a calendar event. start/end like 2026-12-04T14:00; attendees comma-separated. Requires approval."""

        def run():
            people = mail.parse_recipients(attendees) if attendees.strip() else []
            return ctx.calendar.create(title, cal.parse_dt(start), cal.parse_dt(end), people, description)

        return guarded(run)

    @mcp.tool(annotations=WRITES, tags={"calendar"})
    def update_event(event_id: str, title: str = "", start: str = "", end: str = "", description: str = "") -> str:
        """Change an event's title, time or description (only the fields you pass). Requires approval."""

        def run():
            changes = {"title": title, "description": description}
            changes["start"] = cal.parse_dt(start).strftime("%Y-%m-%dT%H:%M") if start else ""
            changes["end"] = cal.parse_dt(end).strftime("%Y-%m-%dT%H:%M") if end else ""
            return ctx.calendar.update(event_id, changes)

        return guarded(run)

    @mcp.tool(annotations=DELETES, tags={"calendar"})
    def delete_event(event_id: str) -> str:
        """Delete (cancel) a calendar event by id. Requires human approval."""
        return guarded(lambda: ctx.calendar.delete(event_id))

    # ----- local documents (RAG) ----------------------------------------------
    @mcp.tool(annotations=READ_ONLY, tags={"rag"})
    def search_documents(query: str, k: int = 4) -> str:
        """Semantic search over the user's local documents (workspace/docs). Returns passages with their source."""
        return guarded(ctx.kb.query, query, max(1, min(int(k), 8)))

    # ----- files and notes -----------------------------------------------------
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
        """Create or overwrite a text file in the workspace (e.g. reports/topic.md). Requires human approval."""
        return guarded(files.write_file, ctx.root, path, content, ctx.settings.max_write_bytes)

    @mcp.tool(annotations=WRITES, tags={"notes"})
    def add_note(title: str, body: str) -> str:
        """Save a markdown note (appends if a note with this title exists). Requires human approval."""
        return guarded(notes.add_note, ctx.root, title, body)

    return mcp


if __name__ == "__main__":  # pragma: no cover - exercised by the stdio integration test
    build_server().run()
