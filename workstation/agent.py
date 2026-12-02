"""High-level API used by the CLI, the web UI and the eval harness."""

from __future__ import annotations

import uuid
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
        graph = build_graph(llm or build_llm(settings), toolbox, max_steps=settings.max_agent_steps)
        return cls(graph, toolbox, settings)

    @staticmethod
    def new_thread() -> str:
        return uuid.uuid4().hex

    async def send(self, message: str, thread_id: str) -> TurnResult:
        config = self._config(thread_id)
        snapshot = await self.graph.aget_state(config)
        self._event_offset[thread_id] = len(snapshot.values.get("events", [])) if snapshot.values else 0
        await self.graph.ainvoke({"messages": [HumanMessage(message)]}, config)
        return await self._result(thread_id)

    async def decide(self, thread_id: str, approved: bool) -> TurnResult:
        await self.graph.ainvoke(Command(resume={"approved": approved}), self._config(thread_id))
        return await self._result(thread_id)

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
