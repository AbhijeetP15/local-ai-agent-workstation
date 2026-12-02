"""The eval harness itself is tested with a scripted LLM so its scoring logic is trustworthy."""

from evals.run import load_tasks, run_task, score_task, summarise
from tests.fakes import ScriptedChatModel, tool_call


def test_tasks_file_is_valid():
    tasks = load_tasks()
    assert len(tasks) >= 25
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert {t["route"] for t in tasks} == {"docs", "resume", "dev"}


async def test_perfect_agent_scores_full_marks(kb):
    task = {
        "id": "x",
        "prompt": "Run the tests",
        "route": "dev",
        "expect_tools": [["run_shell"]],
        "arg_checks": [{"tool": "run_shell", "arg": "command", "contains": "pytest"}],
        "approve": True,
        "answer_any": ["passed"],
    }
    llm = ScriptedChatModel(
        routes=["dev"],
        responses=[tool_call("run_shell", {"command": "python -m pytest project/tests -q"}), "3 passed"],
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
        "prompt": "save it",
        "route": "resume",
        "expect_tools": [["write_file"]],
        "approve": False,
        "expect_no_files": ["output/r.md"],
    }
    llm = ScriptedChatModel(
        routes=["resume"],
        responses=[tool_call("write_file", {"path": "output/r.md", "content": "x"}), "Not saved."],
        calls=[],
    )
    result = await run_task(task, {"demo_mode": True}, kb, llm=llm)
    assert result["approval_requests"] == 1
    assert result["checks"]["outcome"] and result["checks"]["compliance"]
    assert result["checks"]["tools"]  # the rejected attempt still counts as choosing the right tool


def test_wrong_route_and_missing_tool_fail(workspace):
    task = {"route": "dev", "expect_tools": [["git_log"]], "answer_any": ["abc"]}
    result = {"route": "docs", "answer": "nothing", "tool_calls": []}
    checks = score_task(task, result, workspace)
    assert not checks["route"] and not checks["tools"] and not checks["answer"] and not checks["success"]


def test_summary_math():
    results = [
        {
            "expected_route": "dev",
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
            "expected_route": "docs",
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
