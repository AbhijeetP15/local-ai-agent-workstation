"""The LangGraph multi-agent graph.

    START -> supervisor -> {docs | resume | dev} --(tool calls?)--> approval? -> tools --.
                                  ^                                                    |
                                  '----------------------------------------------------'

* ``supervisor`` classifies the request and sets ``route``.
* Each specialist is an LLM bound to its own subset of MCP tools.
* Read-only tool calls go straight to ``tools``. If ANY call in the batch is not
  read-only (file write, note, shell), the graph goes to ``approval``, which
  pauses with ``interrupt()`` until a human approves or rejects.
* ``tools`` re-checks approval before executing (defence in depth), so a
  non-read-only tool can never run without an explicit approval for that call id.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from ..mcp_tools import MCPToolbox
from .prompts import ROUTE_KEYWORDS, ROUTER_PROMPT, SPECIALISTS

Route = Literal["docs", "resume", "dev"]
REJECTED_MESSAGE = (
    "The user REJECTED this action, so it was not executed. Do not retry it. "
    "Tell the user what it would have done and ask how they want to proceed."
)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    route: str
    steps: int
    approved_ids: list[str]
    events: Annotated[list[dict], operator.add]


class RouteDecision(BaseModel):
    """Which specialist agent should handle the request."""

    route: Route = Field(description="docs, resume or dev")
    reason: str = Field(description="One short sentence explaining the choice")


def keyword_route(text: str) -> Route:
    lowered = text.lower()
    for route in ("resume", "dev"):
        if any(word in lowered for word in ROUTE_KEYWORDS[route]):
            return route  # type: ignore[return-value]
    return "docs"


def _transcript(messages: list[BaseMessage], limit: int = 6) -> str:
    lines = []
    for msg in messages[-limit:]:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.text}")
        elif isinstance(msg, AIMessage) and msg.text:
            lines.append(f"Assistant: {msg.text[:300]}")
    return "\n".join(lines)


def specialist_context(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Earlier turns are reduced to plain user/assistant text; the current turn is kept whole.

    Keeps prompts short and avoids sending one agent another agent's tool calls.
    """
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    history = [
        m
        for m in messages[:last_human]
        if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls and m.text)
    ]
    return history[-8:] + list(messages[last_human:])


def build_graph(llm: BaseChatModel, toolbox: MCPToolbox, max_steps: int = 8, checkpointer=None):
    router = llm.with_structured_output(RouteDecision)

    async def supervisor(state: AgentState):
        messages = state["messages"]
        try:
            decision = await router.ainvoke(
                [SystemMessage(ROUTER_PROMPT), HumanMessage(f"Conversation:\n{_transcript(messages)}")]
            )
            route, reason, method = decision.route, decision.reason, "llm"
        except Exception as exc:  # noqa: BLE001 - any router failure falls back to keywords
            route = keyword_route(messages[-1].text)
            reason, method = f"LLM router failed ({type(exc).__name__}); used keyword fallback", "keywords"
        event = {"type": "route", "agent": route, "reason": reason, "method": method}
        return {"route": route, "steps": 0, "approved_ids": [], "events": [event]}

    def make_specialist(name: str):
        spec = SPECIALISTS[name]
        model = llm.bind_tools(toolbox.subset(spec["tools"]))

        async def specialist(state: AgentState):
            steps = state.get("steps", 0)
            if steps >= max_steps:
                note = f"I stopped after {max_steps} steps without finishing. Try a more specific request."
                return {"messages": [AIMessage(note)]}
            response = await model.ainvoke([SystemMessage(spec["prompt"]), *specialist_context(state["messages"])])
            return {"messages": [response], "steps": steps + 1}

        specialist.__name__ = name
        return specialist

    def after_specialist(state: AgentState) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return END
        if any(toolbox.requires_approval(tc["name"]) for tc in last.tool_calls):
            return "approval"
        return "tools"

    async def approval(state: AgentState):
        last: AIMessage = state["messages"][-1]
        actions = [
            {"id": tc["id"], "tool": tc["name"], "args": tc["args"]}
            for tc in last.tool_calls
            if toolbox.requires_approval(tc["name"])
        ]
        # Execution stops here until a human resumes the graph with a decision.
        decision = interrupt({"agent": state["route"], "actions": actions})
        approved = decision is True or (isinstance(decision, dict) and decision.get("approved") is True)
        event = {
            "type": "approval",
            "approved": approved,
            "actions": [a["tool"] for a in actions],
            "calls": actions,
        }
        if approved:
            return Command(goto="tools", update={"approved_ids": [a["id"] for a in actions], "events": [event]})
        rejected = [
            ToolMessage(REJECTED_MESSAGE, tool_call_id=tc["id"], name=tc["name"], status="error")
            for tc in last.tool_calls
        ]
        return Command(goto=state["route"], update={"messages": rejected, "events": [event]})

    async def tools(state: AgentState):
        last: AIMessage = state["messages"][-1]
        route = state["route"]
        allowed = set(SPECIALISTS[route]["tools"])
        approved = set(state.get("approved_ids") or [])
        results, events = [], []
        for tc in last.tool_calls:
            name, args = tc["name"], tc["args"]
            needs_approval = toolbox.requires_approval(name)
            if name not in allowed:
                text, ok = f"ERROR: tool '{name}' is not available to the {route} agent", False
            elif needs_approval and tc["id"] not in approved:
                text, ok = "ERROR: blocked because this action was not approved", False
            else:
                text, is_error = await toolbox.call(name, args)
                ok = not is_error
                text = text if ok else f"ERROR: {text}"
            results.append(ToolMessage(text, tool_call_id=tc["id"], name=name, status="success" if ok else "error"))
            events.append(
                {
                    "type": "tool_call",
                    "agent": route,
                    "tool": name,
                    "args": args,
                    "ok": ok,
                    "approved": tc["id"] in approved if needs_approval else None,
                    "output": text[:600],
                }
            )
        return {"messages": results, "approved_ids": [], "events": events}

    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor)
    for name in SPECIALISTS:
        graph.add_node(name, make_specialist(name))
        graph.add_conditional_edges(name, after_specialist, ["approval", "tools", END])
    graph.add_node("approval", approval, destinations=("tools", *SPECIALISTS))
    graph.add_node("tools", tools)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", lambda s: s["route"], list(SPECIALISTS))
    graph.add_conditional_edges("tools", lambda s: s["route"], list(SPECIALISTS))
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
