import json
import os
import sys

from fastmcp import Client

from workstation.mcp_server import build_server
from workstation.mcp_tools import MCPToolbox

READ_ONLY = {
    "web_search", "fetch_page", "search_emails", "read_email", "list_events", "find_free_slots",
    "search_documents", "list_files", "read_file",
}  # fmt: skip
NEEDS_APPROVAL = {"send_email", "create_event", "update_event", "delete_event", "write_file", "add_note"}


async def test_tool_annotations_drive_approval(settings, kb):
    toolbox = await MCPToolbox(build_server(settings, kb)).load()
    assert set(toolbox.specs) == READ_ONLY | NEEDS_APPROVAL
    assert {n for n in toolbox.specs if toolbox.requires_approval(n)} == NEEDS_APPROVAL
    assert toolbox.requires_approval("some_unknown_tool")  # unknown tools are never trusted


async def test_tools_over_mcp(settings, kb):
    toolbox = await MCPToolbox(build_server(settings, kb)).load()
    text, err = await toolbox.call("search_documents", {"query": "deploy production hotfixes rollback plan"})
    assert not err and json.loads(text)[0]["source"] == "docs/engineering_handbook.md"
    text, err = await toolbox.call("web_search", {"query": "Python 3.13 release date"})
    assert not err and "python.org" in json.loads(text)[0]["url"]
    text, err = await toolbox.call("list_events", {"start_date": "2026-12-07", "end_date": "2026-12-07"})
    assert not err and "Lunch with Sam" in text
    text, err = await toolbox.call(
        "create_event", {"title": "Gym", "start": "2026-12-07T18:00", "end": "2026-12-07T19:00"}
    )
    assert not err and json.loads(text)["title"] == "Gym"


async def test_errors_come_back_as_mcp_errors(settings, kb):
    toolbox = await MCPToolbox(build_server(settings, kb)).load()
    text, err = await toolbox.call("read_file", {"path": "../../etc/passwd"})
    assert err and "outside the workspace" in text
    text, err = await toolbox.call("send_email", {"to": "nobody", "subject": "s", "body": "b"})
    assert err and "Invalid email" in text


async def test_server_works_over_stdio(settings):
    """Proves the server is a real, standalone MCP server any client can launch."""
    from fastmcp.client.transports import StdioTransport

    env = {**os.environ, "WS_WORKSPACE_DIR": str(settings.workspace_dir), "WS_CHROMA_DIR": str(settings.chroma_dir)}
    transport = StdioTransport(command=sys.executable, args=["-m", "workstation.mcp_server"], env=env)
    async with Client(transport) as client:
        names = {t.name for t in await client.list_tools()}
        assert names == READ_ONLY | NEEDS_APPROVAL
        result = await client.call_tool("search_emails", {"query": "lunch"})
        assert "Sam Lee" in result.content[0].text
