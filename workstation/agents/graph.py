"""The LangGraph multi-agent graph.

    START -> supervisor -> {docs | resume | dev} --(tool calls?)--> approval? -> tools --.
                                  ^                                                    |
                                  '----------------------------------------------------'

* ``supervisor`` classifies the request and sets ``route``.
* Each specialist is an LLM bound to its own subset of MCP tools.
* Read-only tool calls go straight to ``tools``. If ANY call in the batch is not
  read-only (send email, calendar change, file write, note), the graph goes to ``approval``, which
  pauses with ``interrupt()`` until a human approves or rejects.
* ``tools`` re-checks approval before executing (defence in depth), so a
  non-read-only tool can never run without an explicit approval for that call id.
"""

from __future__ import annotations

import json
import operator
from collections import Counter
from datetime import datetime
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

Route = Literal["research", "outreach", "planner"]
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

    route: Route = Field(description="research, outreach or planner")
    reason: str = Field(description="One short sentence explaining the choice")


def keyword_route(text: str) -> Route:
    lowered = text.lower()
    for route in ("outreach", "planner"):
        if any(word in lowered for word in ROUTE_KEYWORDS[route]):
            return route  # type: ignore[return-value]
    return "research"


def _transcript(messages: list[BaseMessage], limit: int = 6) -> str:
    lines = []
    for msg in messages[-limit:]:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.text}")
        elif isinstance(msg, AIMessage) and msg.text:
            lines.append(f"Assistant: {msg.text[:300]}")
    return "\n".join(lines)


FINAL_STEP_NOTE = (
    "(System: this is your last step. Do not call any more tools. Answer now using the results above, "
    "and say plainly if anything is still unverified or unfinished.)"
)


# Per-request limits that stop an agent from searching in circles instead of reading what it found.
TOOL_BUDGETS = {"web_search": 4}
TOOL_BUDGETS_MESSAGE = {
    "web_search": "search limit reached (4 per request). Open the most relevant result with fetch_page, "
    "or answer with what you have and say what you could not verify."
}


def _call_key(name: str, args: dict) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, default=str)}"


def _calls_this_turn(messages: list[AnyMessage]) -> dict[str, str]:
    """Map each read-only call made since the last user message to its result."""
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    turn = messages[last_human:]
    results = {m.tool_call_id: m.text for m in turn if isinstance(m, ToolMessage) and m.status != "error"}
    return {
        _call_key(tc["name"], tc["args"]): results[tc["id"]]
        for m in turn
        if isinstance(m, AIMessage)
        for tc in m.tool_calls
        if tc["id"] in results
    }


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


def build_graph(llm: BaseChatModel, toolbox: MCPToolbox, max_steps: int = 8, checkpointer=None, clock=datetime.now):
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
            prompt = spec["prompt"].replace("{now}", clock().strftime("%A %Y-%m-%d %H:%M"))
            context = [SystemMessage(prompt), *specialist_context(state["messages"])]
            last_step = steps == max_steps - 1
            if last_step:
                context.append(HumanMessage(FINAL_STEP_NOTE))
            response = await model.ainvoke(context)
            if last_step and getattr(response, "tool_calls", None):
                # Out of steps: answer with what the agent has instead of starting more work.
                note = f"I stopped after {max_steps} steps without finishing. Try a more specific request."
                response = AIMessage(response.text or note)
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
        done = _calls_this_turn(state["messages"][:-1])
        used = Counter(key.split(":", 1)[0] for key in done)
        for tc in last.tool_calls:
            name, args = tc["name"], tc["args"]
            needs_approval = toolbox.requires_approval(name)
            key = _call_key(name, args)
            if key in done and not needs_approval:
                # Small models sometimes repeat a call verbatim; hand back the earlier result with a nudge.
                text, ok = f"{done[key]}\n\n(Note: you already made this exact call; use this result.)", True
            elif used[name] >= TOOL_BUDGETS.get(name, max_steps):
                text, ok = f"ERROR: {TOOL_BUDGETS_MESSAGE.get(name, 'tool budget reached for this request')}", False
            elif name not in allowed:
                text, ok = f"ERROR: tool '{name}' is not available to the {route} agent", False
            elif needs_approval and tc["id"] not in approved:
                text, ok = "ERROR: blocked because this action was not approved", False
            else:
                text, is_error = await toolbox.call(name, args)
                ok = not is_error
                text = text if ok else f"ERROR: {text}"
            used[name] += 1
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
