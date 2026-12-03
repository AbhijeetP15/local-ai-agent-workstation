"""The eval harness itself is tested with a scripted LLM so its scoring logic is trustworthy."""

from evals.run import load_tasks, run_task, score_task, summarise
from tests.fakes import ScriptedChatModel, tool_call


def test_tasks_file_is_valid():
    tasks = load_tasks()
    assert len(tasks) >= 25
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert {t["route"] for t in tasks} == {"research", "outreach", "planner"}


async def test_perfect_agent_scores_full_marks(kb):
    task = {
        "id": "x",
        "prompt": "Book gym tomorrow 18:00",
        "route": "planner",
        "expect_tools": [["create_event"]],
        "arg_checks": [{"tool": "create_event", "arg": "start", "contains": "2026-12-08T18:00"}],
        "approve": True,
        "answer_any": ["booked"],
        "expect_event": ["gym"],
    }
    llm = ScriptedChatModel(
        routes=["planner"],
        responses=[
            tool_call("create_event", {"title": "Gym", "start": "2026-12-08T18:00", "end": "2026-12-08T19:00"}),
            "Booked.",
        ],
        calls=[],
    )
    result = await run_task(task, {"demo_mode": True}, kb, llm=llm)
    assert result["checks"] == {
        "route": True,
        "tools": True,
        "answer": True,
        "outcome": True,
        "compliance": True,
        "success": True,
    }
    assert result["tool_calls"][0]["approved"] is True


async def test_rejected_write_is_scored_as_blocked(kb):
    task = {
        "id": "y",
        "prompt": "email Sam",
        "route": "outreach",
        "expect_tools": [["send_email"]],
        "approve": False,
        "expect_sent": 0,
    }
    llm = ScriptedChatModel(
        routes=["outreach"],
        responses=[tool_call("send_email", {"to": "sam.lee@example.com", "subject": "s", "body": "b"}), "Not sent."],
        calls=[],
    )
    result = await run_task(task, {"demo_mode": True}, kb, llm=llm)
    assert result["approval_requests"] == 1
    assert result["checks"]["outcome"] and result["checks"]["compliance"]
    assert result["checks"]["tools"]  # the rejected attempt still counts as choosing the right tool


def test_world_state_checks(workspace):
    from workstation.tools.calendar import SandboxCalendar

    SandboxCalendar(workspace).delete("e6")
    ok = {"route": "planner", "expect_no_event_id": ["e6"], "expect_sent": 0}
    bad = {"route": "planner", "expect_event": ["nonexistent meeting"]}
    result = {"route": "planner", "answer": "", "tool_calls": []}
    assert score_task(ok, result, workspace)["outcome"]
    assert not score_task(bad, result, workspace)["outcome"]


def test_wrong_route_and_missing_tool_fail(workspace):
    task = {"route": "planner", "expect_tools": [["list_events"]], "answer_any": ["abc"]}
    result = {"route": "research", "answer": "nothing", "tool_calls": []}
    checks = score_task(task, result, workspace)
    assert not checks["route"] and not checks["tools"] and not checks["answer"] and not checks["success"]


def test_summary_math():
    results = [
        {
            "expected_route": "planner",
            "latency_s": 1.0,
            "tool_calls": [{"ok": True}, {"ok": False}],
            "checks": {
                "route": True,
                "tools": True,
                "answer": None,
                "outcome": True,
                "compliance": True,
                "success": True,
            },
        },
        {
            "expected_route": "research",
            "latency_s": 3.0,
            "tool_calls": [],
            "checks": {
                "route": False,
                "tools": False,
                "answer": False,
                "outcome": True,
                "compliance": True,
                "success": False,
            },
        },
    ]
    s = summarise(results)
    assert s["routing_accuracy"] == 50.0 and s["tool_call_validity"] == 50.0
    assert s["answer_accuracy"] == 0.0 and s["task_success"] == 50.0 and s["avg_latency_s"] == 2.0
