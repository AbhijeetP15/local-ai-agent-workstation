"""High-level API used by the CLI, the web UI and the eval harness."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from .agents.graph import build_graph
from .config import Settings, get_settings
from .llm import build_llm
from .mcp_server import build_server
from .mcp_tools import MCPToolbox
from .rag import KnowledgeBase


@dataclass
class TurnResult:
    status: Literal["done", "needs_approval"]
    answer: str = ""
    route: str | None = None
    pending: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)


class Workstation:
    def __init__(self, graph, toolbox: MCPToolbox, settings: Settings):
        self.graph = graph
        self.toolbox = toolbox
        self.settings = settings
        self._event_offset: dict[str, int] = {}

    @classmethod
    async def create(
        cls,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        kb: KnowledgeBase | None = None,
    ) -> Workstation:
        settings = settings or get_settings()
        server = build_server(settings, kb)
        toolbox = await MCPToolbox(server).load()
        graph = build_graph(llm or build_llm(settings), toolbox, max_steps=settings.max_agent_steps, clock=settings.now)
        return cls(graph, toolbox, settings)

    @staticmethod
    def new_thread() -> str:
        return uuid.uuid4().hex

    async def send(self, message: str, thread_id: str) -> TurnResult:
        result = None
        async for item in self.stream(thread_id, message=message):
            result = item
        return result

    async def decide(self, thread_id: str, approved: bool) -> TurnResult:
        result = None
        async for item in self.stream(thread_id, approved=approved):
            result = item
        return result

    async def stream(
        self, thread_id: str, message: str | None = None, approved: bool | None = None
    ) -> AsyncIterator[dict | TurnResult]:
        """Run one turn (``message``) or resume after an approval (``approved``), yielding progress.

        Yields one ``{"node", "events", "planned"}`` dict per graph step as it finishes, so a UI can
        show which agent is working and which tools it is about to call, then the final ``TurnResult``.
        """
        config = self._config(thread_id)
        if message is not None:
            snapshot = await self.graph.aget_state(config)
            self._event_offset[thread_id] = len(snapshot.values.get("events", [])) if snapshot.values else 0
            graph_input: Any = {"messages": [HumanMessage(message)]}
        else:
            graph_input = Command(resume={"approved": bool(approved)})
        async for update in self.graph.astream(graph_input, config, stream_mode="updates"):
            for node, delta in update.items():
                if node.startswith("__") or not isinstance(delta, dict):
                    continue
                messages = delta.get("messages") or []
                last = messages[-1] if messages else None
                planned = [tc["name"] for tc in last.tool_calls] if isinstance(last, AIMessage) else []
                yield {"node": node, "events": delta.get("events", []), "planned": planned}
        yield await self._result(thread_id)

    async def _result(self, thread_id: str) -> TurnResult:
        snapshot = await self.graph.aget_state(self._config(thread_id))
        values: dict[str, Any] = snapshot.values
        all_events = values.get("events", [])
        # Return only events that are new since the last call, so callers can simply append them.
        events = all_events[self._event_offset.get(thread_id, 0) :]
        self._event_offset[thread_id] = len(all_events)
        if snapshot.interrupts:
            payload = snapshot.interrupts[0].value
            return TurnResult("needs_approval", route=values.get("route"), pending=payload["actions"], events=events)
        last = values["messages"][-1]
        answer = last.text if isinstance(last, AIMessage) else str(last.content)
        return TurnResult("done", answer=answer, route=values.get("route"), events=events)

    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}
