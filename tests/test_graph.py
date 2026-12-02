"""End-to-end graph behaviour with a scripted LLM: routing, tool use and the approval gate."""

from langchain_core.messages import AIMessage

from tests.fakes import ScriptedChatModel, tool_call
from workstation.agent import Workstation
from workstation.agents.graph import keyword_route, specialist_context


async def make(settings, kb, routes, responses):
    llm = ScriptedChatModel(routes=list(routes), responses=list(responses), calls=[])
    return await Workstation.create(settings, llm=llm, kb=kb), llm


async def test_docs_question_uses_rag_without_approval(settings, kb):
    ws, _ = await make(
        settings,
        kb,
        ["docs"],
        [
            tool_call("search_documents", {"query": "on-call stipend"}),
            "The stipend is $400 per week [docs/engineering_handbook.md].",
        ],
    )
    result = await ws.send("What is the on-call stipend?", "t1")
    assert result.status == "done" and result.route == "docs"
    assert "$400" in result.answer
    calls = [e for e in result.events if e["type"] == "tool_call"]
    assert calls[0]["tool"] == "search_documents" and calls[0]["ok"]


async def test_write_pauses_for_approval_and_runs_when_approved(settings, kb):
    ws, _ = await make(
        settings,
        kb,
        ["dev"],
        [
            tool_call("write_file", {"path": "output/todo.md", "content": "- ship it"}),
            "Saved output/todo.md.",
        ],
    )
    paused = await ws.send("Create output/todo.md with '- ship it'", "t2")
    assert paused.status == "needs_approval"
    assert paused.pending[0]["tool"] == "write_file"
    assert not (settings.workspace_dir / "output/todo.md").exists()  # nothing written yet

    done = await ws.decide("t2", approved=True)
    assert done.status == "done"
    assert (settings.workspace_dir / "output/todo.md").read_text() == "- ship it"


async def test_rejected_shell_command_never_runs(settings, kb):
    ws, llm = await make(
        settings,
        kb,
        ["dev"],
        [
            tool_call("run_shell", {"command": "ls"}),
            "Okay, I did not run it.",
        ],
    )
    paused = await ws.send("list files with ls", "t3")
    assert paused.pending == [{"id": "call_run_shell", "tool": "run_shell", "args": {"command": "ls"}}]
    done = await ws.decide("t3", approved=False)
    assert done.status == "done"
    assert not any(e["type"] == "tool_call" for e in done.events)
    approval = next(e for e in done.events if e["type"] == "approval")
    assert approval["approved"] is False and approval["actions"] == ["run_shell"]
    # The agent was told about the rejection.
    assert "REJECTED" in llm.calls[-1][-1].content


async def test_mixed_batch_requires_approval_for_whole_batch(settings, kb):
    ws, _ = await make(
        settings,
        kb,
        ["dev"],
        [
            AIMessage(
                "",
                tool_calls=[
                    {"name": "git_status", "args": {"repo_path": "project"}, "id": "a"},
                    {"name": "add_note", "args": {"title": "Git", "body": "pricing changed"}, "id": "b"},
                ],
            ),
            "Done.",
        ],
    )
    paused = await ws.send("check git status and note it", "t4")
    assert [p["tool"] for p in paused.pending] == ["add_note"]
    done = await ws.decide("t4", approved=True)
    tools = {e["tool"]: e for e in done.events if e["type"] == "tool_call"}
    assert tools["git_status"]["approved"] is None and tools["add_note"]["approved"] is True
    assert (settings.workspace_dir / "notes/git.md").exists()


async def test_agent_cannot_use_tools_outside_its_role(settings, kb):
    ws, _ = await make(
        settings,
        kb,
        ["docs"],
        [
            tool_call("git_log", {}),
            "I can't do that.",
        ],
    )
    result = await ws.send("What does the handbook say?", "t5")
    event = next(e for e in result.events if e["type"] == "tool_call")
    assert not event["ok"] and "not available to the docs agent" in event["output"]


async def test_router_failure_falls_back_to_keywords(settings, kb):
    ws, _ = await make(settings, kb, [], ["Here is how to tailor your resume."])
    result = await ws.send("Tailor my resume to the job description", "t6")
    assert result.route == "resume"
    assert result.events[0]["method"] == "keywords"


async def test_step_limit_stops_runaway_loops(settings, kb):
    settings.max_agent_steps = 2
    ws, _ = await make(settings, kb, ["dev"], [tool_call("list_files", {}, f"c{i}") for i in range(5)])
    result = await ws.send("loop forever", "t7")
    assert result.status == "done" and "stopped after 2 steps" in result.answer


async def test_multi_turn_memory(settings, kb):
    ws, llm = await make(settings, kb, ["docs", "docs"], ["First answer.", "Second answer."])
    await ws.send("first question", "t8")
    await ws.send("follow up", "t8")
    texts = [m.content for m in llm.calls[-1]]
    assert "first question" in texts and "First answer." in texts


def test_keyword_route():
    assert keyword_route("Tailor my resume") == "resume"
    assert keyword_route("show the git log") == "dev"
    assert keyword_route("What is the vacation policy?") == "docs"


def test_specialist_context_strips_old_tool_traffic():
    from langchain_core.messages import HumanMessage, ToolMessage

    msgs = [
        HumanMessage("q1"),
        tool_call("read_file", {"path": "x"}),
        ToolMessage("data", tool_call_id="call_read_file"),
        AIMessage("a1"),
        HumanMessage("q2"),
    ]
    assert [m.content for m in specialist_context(msgs)] == ["q1", "a1", "q2"]
