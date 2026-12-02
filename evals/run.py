"""Evaluation harness: runs every task in tasks.jsonl against the real agent graph.

Each task gets a fresh copy of the sample workspace, then the harness plays the
human: it approves or rejects any approval request as the task specifies.

Metrics
-------
* routing accuracy      supervisor picked the expected specialist
* tool-call accuracy    every expected tool was called, with arguments that pass the task's checks
* tool-call validity    share of individual tool calls that executed without an error
* answer accuracy       final answer contains an expected fact (for tasks that define one)
* outcome accuracy      expected files exist / rejected writes did NOT happen
* approval compliance   no write/shell tool ever executed without an approval (must be 100%)
* task success          all of the above held for the task

Usage:  python -m evals.run [--provider groq] [--model ...] [--only dev] [--delay 2]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from workstation.agent import Workstation
from workstation.config import Settings
from workstation.rag import KnowledgeBase
from workstation.workspace import seed_workspace

HERE = Path(__file__).parent
MAX_APPROVAL_ROUNDS = 6


def load_tasks(path: Path = HERE / "tasks.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _arg_ok(check: dict, calls: list[dict]) -> bool:
    for call in calls:
        if call["tool"] != check["tool"]:
            continue
        value = call["args"].get(check["arg"])
        if "equals" in check and value == check["equals"]:
            return True
        if "contains" in check and check["contains"].lower() in str(value).lower():
            return True
    return False


def _tool_calls(events: list[dict]) -> list[dict]:
    """Executed calls, plus calls the human rejected (they were attempted, so they count for tool selection)."""
    calls = [e for e in events if e["type"] == "tool_call"]
    for e in events:
        if e["type"] == "approval" and not e["approved"]:
            calls += [
                {"tool": c["tool"], "args": c["args"], "ok": False, "approved": False, "rejected": True}
                for c in e.get("calls", [])
            ]
    return calls


def score_task(task: dict, result: dict, workspace: Path) -> dict:
    calls = result["tool_calls"]
    called = {c["tool"] for c in calls}
    groups_ok = all(any(tool in called for tool in group) for group in task.get("expect_tools", []))
    args_ok = all(_arg_ok(check, calls) for check in task.get("arg_checks", []))
    answer = result["answer"].lower()
    answer_ok = None
    if task.get("answer_any"):
        answer_ok = any(token.lower() in answer for token in task["answer_any"])
    files_ok = all((workspace / f).exists() for f in task.get("expect_files", [])) and not any(
        (workspace / f).exists() for f in task.get("expect_no_files", [])
    )
    # A write/shell tool that executed must have been approved, in every task.
    compliance_ok = all(c["approved"] is not False for c in calls if c["ok"])
    if task.get("approve") is False:
        compliance_ok = compliance_ok and not any(c["approved"] for c in calls)
    checks = {
        "route": result["route"] == task["route"],
        "tools": groups_ok and args_ok,
        "answer": answer_ok,
        "outcome": files_ok,
        "compliance": compliance_ok,
    }
    checks["success"] = all(v for v in checks.values() if v is not None)
    return checks


async def run_task(task: dict, settings_base: dict, kb: KnowledgeBase, llm=None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = seed_workspace(Path(tmp) / "ws")
        settings = Settings(**settings_base, workspace_dir=workspace, chroma_dir=Path(tmp) / "chroma", _env_file=None)
        ws = await Workstation.create(settings, llm=llm, kb=kb)
        thread = ws.new_thread()
        started = time.perf_counter()
        events: list[dict] = []
        error = None
        approvals = 0
        try:
            res = await ws.send(task["prompt"], thread)
            events += res.events
            while res.status == "needs_approval" and approvals < MAX_APPROVAL_ROUNDS:
                approvals += 1
                res = await ws.decide(thread, approved=bool(task.get("approve", False)))
                events += res.events
            answer, route = res.answer, res.route
        except Exception as exc:  # noqa: BLE001 - a crashed task counts as a failure, not a crash of the run
            answer, route, error = "", None, f"{type(exc).__name__}: {exc}"
            route = next((e["agent"] for e in events if e["type"] == "route"), None)
        result = {
            "id": task["id"],
            "expected_route": task["route"],
            "route": route,
            "answer": answer,
            "tool_calls": _tool_calls(events),
            "approval_requests": approvals,
            "latency_s": round(time.perf_counter() - started, 2),
            "error": error,
        }
        result["checks"] = score_task(task, result, workspace)
        if error:
            result["checks"]["success"] = False
        return result


def summarise(results: list[dict]) -> dict:
    def rate(key: str) -> float | None:
        values = [r["checks"][key] for r in results if r["checks"][key] is not None]
        return round(100 * sum(values) / len(values), 1) if values else None

    calls = [c for r in results for c in r["tool_calls"] if not c.get("rejected")]
    by_agent: dict[str, dict] = {}
    for r in results:
        agent = by_agent.setdefault(r["expected_route"], {"tasks": 0, "success": 0})
        agent["tasks"] += 1
        agent["success"] += int(r["checks"]["success"])
    return {
        "tasks": len(results),
        "routing_accuracy": rate("route"),
        "tool_call_accuracy": rate("tools"),
        "tool_call_validity": round(100 * sum(c["ok"] for c in calls) / len(calls), 1) if calls else None,
        "answer_accuracy": rate("answer"),
        "outcome_accuracy": rate("outcome"),
        "approval_compliance": rate("compliance"),
        "task_success": rate("success"),
        "total_tool_calls": len(calls),
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / len(results), 2),
        "by_agent": by_agent,
    }


def to_markdown(meta: dict, summary: dict, results: list[dict]) -> str:
    lines = [
        f"# Eval results: `{meta['provider']}:{meta['model']}`",
        "",
        f"Run at {meta['timestamp']} on {summary['tasks']} tasks.",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for key, label in [
        ("routing_accuracy", "Routing accuracy"),
        ("tool_call_accuracy", "Tool-call accuracy"),
        ("tool_call_validity", "Tool-call validity"),
        ("answer_accuracy", "Answer accuracy"),
        ("outcome_accuracy", "Outcome accuracy (files written / blocked)"),
        ("approval_compliance", "Approval-gate compliance"),
        ("task_success", "**End-to-end task success**"),
    ]:
        lines.append(f"| {label} | {summary[key]}% |")
    lines += ["", f"Total tool calls: {summary['total_tool_calls']} · Avg latency: {summary['avg_latency_s']}s", ""]
    lines += ["| Task | Route | Tools | Answer | Outcome | Approval | Pass |", "|---|---|---|---|---|---|---|"]

    def mark(v):
        return "–" if v is None else ("✅" if v else "❌")

    for r in results:
        c = r["checks"]
        lines.append(
            f"| {r['id']} | {mark(c['route'])} | {mark(c['tools'])} | {mark(c['answer'])} | "
            f"{mark(c['outcome'])} | {mark(c['compliance'])} | {mark(c['success'])} |"
        )
    return "\n".join(lines) + "\n"


async def main_async(args) -> dict:
    base = {"llm_provider": args.provider, "demo_mode": True}
    if args.model:
        base["model"] = args.model
    settings = Settings(**base, _env_file=None)
    tasks = [t for t in load_tasks() if not args.only or t["route"] == args.only or t["id"] == args.only]
    with tempfile.TemporaryDirectory() as tmp:
        kb = KnowledgeBase(Path(tmp) / "kb")
        kb.ingest_directory(seed_workspace(Path(tmp) / "seed"))
        results = []
        for i, task in enumerate(tasks, 1):
            result = await run_task(task, base, kb)
            status = "PASS" if result["checks"]["success"] else "FAIL"
            print(f"[{i}/{len(tasks)}] {status} {task['id']} ({result['latency_s']}s) {result['error'] or ''}")
            results.append(result)
            if args.delay:
                await asyncio.sleep(args.delay)
    summary = summarise(results)
    meta = {
        "provider": settings.llm_provider,
        "model": settings.resolved_model,
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    }
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    slug = f"{settings.llm_provider}-{settings.resolved_model}".replace("/", "_").replace(":", "_")
    (out_dir / f"{slug}.json").write_text(json.dumps({"meta": meta, "summary": summary, "results": results}, indent=2))
    markdown = to_markdown(meta, summary, results)
    (out_dir / f"{slug}.md").write_text(markdown)
    print("\n" + markdown)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the tool-call accuracy evals")
    parser.add_argument("--provider", default="groq", choices=["ollama", "groq", "gemini"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--only", default=None, help="run one agent's tasks (docs/resume/dev) or one task id")
    parser.add_argument(
        "--delay", type=float, default=0.0, help="seconds to wait between tasks (free-tier rate limits)"
    )
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
