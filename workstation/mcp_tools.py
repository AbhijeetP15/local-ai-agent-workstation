"""Turn MCP tools into LangChain tools the agents can bind to an LLM.

Every call goes through a real MCP client session (``fastmcp.Client``), so the
agents use the server exactly like any other MCP client would. The approval
policy is read from each tool's MCP annotations: a tool is safe to run without
asking only if the server marks it ``readOnlyHint=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastmcp import Client
from langchain_core.tools import StructuredTool


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    read_only: bool


class MCPToolbox:
    def __init__(self, server_or_target: Any):
        """``server_or_target`` is a FastMCP instance (in-memory) or a stdio/HTTP target."""
        self._target = server_or_target
        self.specs: dict[str, ToolSpec] = {}
        self.tools: dict[str, StructuredTool] = {}

    async def load(self) -> MCPToolbox:
        async with Client(self._target) as client:
            listed = await client.list_tools()
        for tool in listed:
            annotations = tool.annotations
            read_only = bool(annotations and annotations.read_only_hint)
            spec = ToolSpec(tool.name, tool.description or "", tool.input_schema, read_only)
            self.specs[tool.name] = spec
            self.tools[tool.name] = self._to_langchain(spec)
        return self

    def requires_approval(self, tool_name: str) -> bool:
        spec = self.specs.get(tool_name)
        return spec is None or not spec.read_only

    def subset(self, names: list[str]) -> list[StructuredTool]:
        missing = [n for n in names if n not in self.tools]
        if missing:
            raise KeyError(f"MCP server does not expose: {missing}")
        return [self.tools[n] for n in names]

    async def call(self, name: str, args: dict) -> tuple[str, bool]:
        """Call a tool over MCP. Returns ``(text, is_error)``."""
        async with Client(self._target) as client:
            result = await client.call_tool(name, args, raise_on_error=False)
        text = "\n".join(getattr(block, "text", str(block)) for block in result.content)
        return text, bool(result.is_error)

    def _to_langchain(self, spec: ToolSpec) -> StructuredTool:
        async def _run(**kwargs) -> str:
            text, is_error = await self.call(spec.name, kwargs)
            return f"ERROR: {text}" if is_error else text

        return StructuredTool(
            name=spec.name,
            description=spec.description,
            args_schema=spec.input_schema,
            coroutine=_run,
        )
