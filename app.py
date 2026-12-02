"""Gradio web UI. Runs locally (`python app.py`) and as the public Hugging Face Space demo."""

from __future__ import annotations

import asyncio
import json
import os

import gradio as gr

from workstation.agent import TurnResult, Workstation
from workstation.config import get_settings
from workstation.workspace import seed_workspace

REPO_URL = "https://github.com/AbhijeetP15/local-ai-agent-workstation"
MAX_TURNS_PER_SESSION = int(os.getenv("WS_MAX_TURNS_PER_SESSION", "40"))

EXAMPLES = [
    "What does the engineering handbook say about Friday deployments?",
    "How fast must a lost laptop be reported, and how long does production DB access last?",
    "Compare my resume to the job description and list the gaps.",
    "Show the last 3 commits and what's uncommitted in the project repo.",
    "Run the project's tests.",
    "Save a note titled 'Coupon review' summarising the uncommitted pricing change.",
]

settings = get_settings()
_workstation: Workstation | None = None
_lock = asyncio.Lock()


async def get_workstation() -> Workstation:
    global _workstation
    async with _lock:
        if _workstation is None:
            seed_workspace(settings.workspace_dir)
            _workstation = await Workstation.create(settings)
    return _workstation


def render_trace(events: list[dict]) -> str:
    if not events:
        return "_The agent's routing decisions, tool calls and approvals will appear here._"
    lines = []
    for e in events:
        if e["type"] == "route":
            lines.append(f"🧭 **Supervisor → {e['agent']} agent** · {e['reason']}")
        elif e["type"] == "tool_call":
            icon = "✅" if e["ok"] else "⚠️"
            args = json.dumps(e["args"])
            args = args if len(args) < 140 else args[:140] + "…"
            lines.append(f"{icon} `{e['tool']}` {args}")
        elif e["type"] == "approval":
            verdict = "✅ approved" if e["approved"] else "⛔ rejected"
            lines.append(f"🧑 **Human {verdict}:** {', '.join(e['actions'])}")
        elif e["type"] == "pending":
            lines.append(f"⏸️ **Waiting for approval:** {', '.join(e['actions'])}")
    return "\n\n".join(lines)


def render_pending(pending: list[dict]) -> str:
    parts = ["### ⏸️ Approval required", "The agent wants to run:"]
    for action in pending:
        args = action["args"]
        if action["tool"] == "write_file":
            body = f"**write_file** → `{args.get('path')}`\n```\n{str(args.get('content', ''))[:1500]}\n```"
        elif action["tool"] == "run_shell":
            body = f"**run_shell**\n```bash\n{args.get('command')}\n```"
        else:
            body = f"**{action['tool']}**\n```json\n{json.dumps(args, indent=2)[:1500]}\n```"
        parts.append(body)
    return "\n\n".join(parts)


def _apply(result: TurnResult, history: list, trace: list):
    trace = trace + result.events
    if result.status == "needs_approval":
        trace.append({"type": "pending", "actions": [a["tool"] for a in result.pending]})
        return history, trace, gr.update(value=render_pending(result.pending)), gr.update(visible=True)
    history = history + [{"role": "assistant", "content": result.answer or "(no answer)"}]
    return history, trace, gr.update(value=""), gr.update(visible=False)


async def on_send(message: str, history: list, trace: list, thread_id: str, turns: int):
    message = (message or "").strip()
    if not message:
        return history, "", render_trace(trace), trace, gr.update(), gr.update(), turns
    if turns >= MAX_TURNS_PER_SESSION:
        history = history + [{"role": "assistant", "content": "Demo limit reached for this session. Refresh the page."}]
        return history, "", render_trace(trace), trace, gr.update(), gr.update(), turns
    history = history + [{"role": "user", "content": message}]
    try:
        ws = await get_workstation()
        result = await ws.send(message, thread_id)
    except Exception as exc:  # noqa: BLE001 - show provider/rate-limit errors in the chat
        history = history + [{"role": "assistant", "content": f"⚠️ {type(exc).__name__}: {exc}"}]
        return history, "", render_trace(trace), trace, gr.update(), gr.update(visible=False), turns + 1
    history, trace, pending_md, pending_box = _apply(result, history, trace)
    return history, "", render_trace(trace), trace, pending_md, pending_box, turns + 1


async def on_decide(approved: bool, history: list, trace: list, thread_id: str):
    try:
        ws = await get_workstation()
        result = await ws.decide(thread_id, approved=approved)
    except Exception as exc:  # noqa: BLE001
        history = history + [{"role": "assistant", "content": f"⚠️ {type(exc).__name__}: {exc}"}]
        return history, render_trace(trace), trace, gr.update(), gr.update(visible=False)
    history, trace, pending_md, pending_box = _apply(result, history, trace)
    return history, render_trace(trace), trace, pending_md, pending_box


async def on_approve(history: list, trace: list, thread_id: str):
    return await on_decide(True, history, trace, thread_id)


async def on_reject(history: list, trace: list, thread_id: str):
    return await on_decide(False, history, trace, thread_id)


def list_workspace() -> str:
    from workstation.tools.files import list_files

    return "\n".join(f"- `{p}`" for p in list_files(settings.workspace_dir))


async def on_reset():
    seed_workspace(settings.workspace_dir, reset=True)
    return list_workspace(), [], [], render_trace([]), Workstation.new_thread(), gr.update(visible=False), 0


CSS = """
#pending {border: 2px solid #f59e0b; border-radius: 10px; padding: 12px;}
footer {display: none !important;}
"""


def build_ui() -> gr.Blocks:
    mode = "sandboxed public demo" if settings.demo_mode else "local"
    with gr.Blocks(title="Local AI Agent Workstation") as demo:
        gr.Markdown(
            f"# 🖥️ Local AI Agent Workstation\n"
            f"A LangGraph supervisor routes your request to a **Document Q&A**, **Resume Tailoring** or "
            f"**Developer** agent. Agents use file, Git, notes and document-search tools served over **MCP** "
            f"(FastMCP), search documents with **ChromaDB**, and **must get your approval** before writing a "
            f"file or running a command.\n\n"
            f"Model: `{settings.llm_provider}:{settings.resolved_model}` · Mode: {mode} · "
            f"[Source code and docs]({REPO_URL})"
        )
        thread_id = gr.State(Workstation.new_thread)
        trace = gr.State([])
        turns = gr.State(0)
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=520, label="Conversation")
                with gr.Row():
                    box = gr.Textbox(
                        placeholder="Ask about the docs, your resume, or the code…",
                        scale=5,
                        show_label=False,
                        autofocus=True,
                    )
                    send = gr.Button("Send", variant="primary", scale=1)
                gr.Examples(EXAMPLES, inputs=box, label="Try one")
            with gr.Column(scale=2):
                with gr.Group(visible=False, elem_id="pending") as pending_box:
                    pending_md = gr.Markdown()
                    with gr.Row():
                        approve = gr.Button("✅ Approve", variant="primary")
                        reject = gr.Button("⛔ Reject", variant="stop")
                with gr.Tab("Agent trace"):
                    trace_md = gr.Markdown(render_trace([]))
                with gr.Tab("Workspace"):
                    gr.Markdown("Everything the agents can touch lives in this sandbox. Writes show up here.")
                    files_md = gr.Markdown(list_workspace)
                    with gr.Row():
                        refresh = gr.Button("Refresh")
                        reset = gr.Button("Reset sandbox")

        send_args = dict(
            fn=on_send,
            inputs=[box, chat, trace, thread_id, turns],
            outputs=[chat, box, trace_md, trace, pending_md, pending_box, turns],
        )
        send.click(**send_args)
        box.submit(**send_args)
        decide_outputs = [chat, trace_md, trace, pending_md, pending_box]
        approve.click(on_approve, [chat, trace, thread_id], decide_outputs)
        reject.click(on_reject, [chat, trace, thread_id], decide_outputs)
        refresh.click(list_workspace, outputs=files_md)
        reset.click(on_reset, outputs=[files_md, chat, trace, trace_md, thread_id, pending_box, turns])
    return demo


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=4).launch(
        server_name=os.getenv("HOST", "127.0.0.1"), server_port=int(os.getenv("PORT", "7860")), css=CSS
    )
