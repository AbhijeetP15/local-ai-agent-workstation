"""End-to-end graph behaviour with a scripted LLM: routing, tool use and the approval gate."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fakes import ScriptedChatModel, tool_call
from workstation.agent import Workstation
from workstation.agents.graph import keyword_route, specialist_context
from workstation.tools.calendar import SandboxCalendar
from workstation.tools.mail import SandboxMail


async def make(settings, kb, routes, responses):
    llm = ScriptedChatModel(routes=list(routes), responses=list(responses), calls=[])
    return await Workstation.create(settings, llm=llm, kb=kb), llm


async def test_research_uses_web_tools_without_approval(settings, kb):
    ws, llm = await make(settings, kb, ["research"], [
        tool_call("web_search", {"query": "Model Context Protocol announced"}),
        tool_call("fetch_page", {"url": "https://www.anthropic.com/news/model-context-protocol"}, "c2"),
        "Anthropic announced MCP on Nov 25, 2024 [source](https://www.anthropic.com/news/model-context-protocol).",
    ])  # fmt: skip
    result = await ws.send("When was MCP announced?", "t1")
    assert result.status == "done" and result.route == "research"
    calls = [e for e in result.events if e["type"] == "tool_call"]
    assert [c["tool"] for c in calls] == ["web_search", "fetch_page"] and all(c["ok"] for c in calls)
    assert "Nov 25, 2024" in calls[1]["output"]
    assert "Current date and time:" in llm.calls[0][0].content  # the prompt is given today's date


async def test_send_email_pauses_and_sends_only_when_approved(settings, kb):
    ws, _ = await make(settings, kb, ["outreach"], [
        tool_call("send_email", {"to": "maria.garcia@contoso.example", "subject": "Times", "body": "Tue 2pm?"}),
        "Sent.",
    ])  # fmt: skip
    paused = await ws.send("Reply to Maria with times", "t2")
    assert paused.status == "needs_approval" and paused.pending[0]["tool"] == "send_email"
    assert SandboxMail(settings.workspace_dir).sent() == []  # nothing sent yet
    done = await ws.decide("t2", approved=True)
    assert done.status == "done"
    assert SandboxMail(settings.workspace_dir).sent()[0]["subject"] == "Times"


async def test_rejected_calendar_delete_never_runs(settings, kb):
    ws, llm = await make(settings, kb, ["planner"], [tool_call("delete_event", {"event_id": "e5"}), "Okay, kept it."])
    paused = await ws.send("Cancel my dentist appointment", "t3")
    assert paused.pending == [{"id": "call_delete_event", "tool": "delete_event", "args": {"event_id": "e5"}}]
    done = await ws.decide("t3", approved=False)
    assert done.status == "done"
    assert not any(e["type"] == "tool_call" for e in done.events)
    assert any(e["id"] == "e5" for e in SandboxCalendar(settings.workspace_dir)._load())
    assert "REJECTED" in llm.calls[-1][-1].content  # the agent was told about the rejection


async def test_mixed_batch_requires_approval_for_whole_batch(settings, kb):
    ws, _ = await make(settings, kb, ["planner"], [
        AIMessage("", tool_calls=[
            {"name": "find_free_slots", "args": {"day": "2026-12-07", "duration_minutes": 30}, "id": "a"},
            {"name": "create_event", "args": {"title": "Gym", "start": "2026-12-07T17:00",
                                              "end": "2026-12-07T18:00"}, "id": "b"},
        ]),
        "Booked.",
    ])  # fmt: skip
    paused = await ws.send("find time and book gym", "t4")
    assert [p["tool"] for p in paused.pending] == ["create_event"]
    done = await ws.decide("t4", approved=True)
    tools = {e["tool"]: e for e in done.events if e["type"] == "tool_call"}
    assert tools["find_free_slots"]["approved"] is None and tools["create_event"]["approved"] is True


async def test_agent_cannot_use_tools_outside_its_role(settings, kb):
    ws, _ = await make(
        settings, kb, ["research"], [tool_call("send_email", {"to": "a@b.com", "subject": "s", "body": "b"}), "Can't."]
    )
    paused = await ws.send("look something up", "t5")
    done = await ws.decide("t5", approved=True) if paused.status == "needs_approval" else paused
    event = next(e for e in done.events if e["type"] == "tool_call")
    assert not event["ok"] and "not available to the research agent" in event["output"]
    assert SandboxMail(settings.workspace_dir).sent() == []


async def test_router_failure_falls_back_to_keywords(settings, kb):
    ws, _ = await make(settings, kb, [], ["Here is your schedule."])
    result = await ws.send("What's on my calendar tomorrow?", "t6")
    assert result.route == "planner" and result.events[0]["method"] == "keywords"


async def test_step_limit_stops_runaway_loops(settings, kb):
    settings.max_agent_steps = 2
    ws, _ = await make(settings, kb, ["research"], [tool_call("list_files", {}, f"c{i}") for i in range(5)])
    result = await ws.send("loop forever", "t7")
    assert result.status == "done" and "stopped after 2 steps" in result.answer


async def test_last_step_asks_for_an_answer_without_tools(settings, kb):
    settings.max_agent_steps = 2
    responses = [tool_call("list_files", {}, "c0"), "Here is what I found so far."]
    ws, llm = await make(settings, kb, ["research"], responses)
    result = await ws.send("look around", "t9")
    assert result.answer == "Here is what I found so far."
    assert "last step" in llm.calls[-1][-1].content


async def test_repeated_identical_call_returns_earlier_result(settings, kb):
    responses = [tool_call("list_files", {}, "c0"), tool_call("list_files", {}, "c1"), "Done."]
    ws, _ = await make(settings, kb, ["research"], responses)
    result = await ws.send("list my files", "t10")
    calls = [e for e in result.events if e["type"] == "tool_call"]
    assert len(calls) == 2 and all(c["ok"] for c in calls)
    assert "already made this exact call" in calls[1]["output"]


async def test_web_search_budget_pushes_agent_to_read_results(settings, kb):
    searches = [tool_call("web_search", {"query": f"python release {i}"}, f"s{i}") for i in range(5)]
    ws, _ = await make(settings, kb, ["research"], [*searches, "Answer."])
    result = await ws.send("when was python 3.13 released?", "t11")
    calls = [e for e in result.events if e["type"] == "tool_call"]
    assert [c["ok"] for c in calls] == [True] * 4 + [False]
    assert "search limit reached" in calls[-1]["output"]


async def test_multi_turn_memory(settings, kb):
    ws, llm = await make(settings, kb, ["research", "research"], ["First answer.", "Second answer."])
    await ws.send("first question", "t8")
    await ws.send("follow up", "t8")
    texts = [m.content for m in llm.calls[-1]]
    assert "first question" in texts and "First answer." in texts


def test_keyword_route():
    assert keyword_route("Email the recruiter back") == "outreach"
    assert keyword_route("What meetings do I have on Friday?") == "planner"
    assert keyword_route("Who invented the transistor?") == "research"


def test_specialist_context_strips_old_tool_traffic():
    msgs = [
        HumanMessage("q1"), tool_call("read_file", {"path": "x"}),
        ToolMessage("data", tool_call_id="call_read_file"), AIMessage("a1"), HumanMessage("q2"),
    ]  # fmt: skip
    assert [m.content for m in specialist_context(msgs)] == ["q1", "a1", "q2"]


async def test_executor_refuses_unapproved_calls_even_if_routing_is_bypassed(settings, kb):
    """Layer 2 of the gate: the tool node itself re-checks approval, independent of graph routing."""
    ws, _ = await make(settings, kb, [], [])
    state = {
        "route": "outreach",
        "approved_ids": [],
        "messages": [
            HumanMessage("send it"),
            tool_call("send_email", {"to": "a@b.com", "subject": "s", "body": "b"}, "x1"),
        ],
    }
    result = await ws.graph.nodes["tools"].bound.ainvoke(state)
    [event] = result["events"]
    assert not event["ok"] and "not approved" in event["output"]
    assert SandboxMail(settings.workspace_dir).sent() == []
