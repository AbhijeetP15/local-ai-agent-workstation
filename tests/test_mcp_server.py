import json
import os
import sys

from fastmcp import Client

from workstation.mcp_server import build_server
from workstation.mcp_tools import MCPToolbox

READ_ONLY = {
    "search_files",
    "list_files",
    "read_file",
    "git_status",
    "git_log",
    "git_diff",
    "list_notes",
    "search_notes",
    "search_documents",
}
NEEDS_APPROVAL = {"write_file", "add_note", "run_shell"}


async def test_tool_annotations_drive_approval(settings, kb):
    toolbox = await MCPToolbox(build_server(settings, kb)).load()
    assert set(toolbox.specs) == READ_ONLY | NEEDS_APPROVAL
    assert {n for n in toolbox.specs if toolbox.requires_approval(n)} == NEEDS_APPROVAL
    assert toolbox.requires_approval("some_unknown_tool")  # unknown tools are never trusted


async def test_tools_over_mcp(settings, kb):
    toolbox = await MCPToolbox(build_server(settings, kb)).load()
    text, err = await toolbox.call("search_documents", {"query": "deploy production hotfixes rollback plan"})
    assert not err and json.loads(text)[0]["source"] == "docs/engineering_handbook.md"
    text, err = await toolbox.call("git_log", {"repo_path": "project", "max_count": 2})
    assert not err and "pricing" in text


async def test_errors_come_back_as_mcp_errors(settings, kb):
    toolbox = await MCPToolbox(build_server(settings, kb)).load()
    text, err = await toolbox.call("read_file", {"path": "../../etc/passwd"})
    assert err and "outside the workspace" in text


async def test_server_works_over_stdio(settings):
    """Proves the server is a real, standalone MCP server any client can launch."""
    from fastmcp.client.transports import StdioTransport

    env = {**os.environ, "WS_WORKSPACE_DIR": str(settings.workspace_dir), "WS_CHROMA_DIR": str(settings.chroma_dir)}
    transport = StdioTransport(command=sys.executable, args=["-m", "workstation.mcp_server"], env=env)
    async with Client(transport) as client:
        names = {t.name for t in await client.list_tools()}
        assert names == READ_ONLY | NEEDS_APPROVAL
        result = await client.call_tool("list_notes", {})
        assert "standup" in result.content[0].text
