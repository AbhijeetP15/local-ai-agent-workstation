"""Gradio web UI. Runs locally (`python app.py`) and as the hosted public demo."""

from __future__ import annotations

import asyncio
import json
import os

import gradio as gr

from workstation import board as board_ui
from workstation.agent import TurnResult, Workstation
from workstation.config import get_settings
from workstation.workspace import seed_workspace

REPO_URL = "https://github.com/AbhijeetP15/local-ai-agent-workstation"
MAX_TURNS_PER_SESSION = int(os.getenv("WS_MAX_TURNS_PER_SESSION", "40"))

EXAMPLES = [
    "What's on my calendar tomorrow?",
    "Find a free 30-minute slot on Thursday and book 'Mock interview practice'.",
    "Summarise my unread emails and tell me what needs a reply.",
    "Reply to the Contoso recruiter with three times I'm free next week for the interview.",
    "When was the Model Context Protocol announced, and by whom? Cite sources.",
    "Research what LangGraph interrupts are and save a short report to reports/langgraph.md.",
]

settings = get_settings()
_workstation: Workstation | None = None
_lock = asyncio.Lock()


async def get_workstation() -> Workstation:
    global _workstation
    if _workstation is not None:
        return _workstation
    async with _lock:
        if _workstation is None:
            seed_workspace(settings.workspace_dir)
            _workstation = await Workstation.create(settings)
    return _workstation


async def warm_up() -> None:
    """Load the agents, MCP server and embedding model before the first visitor asks anything."""
    if settings.demo_mode and settings.google_mode == "sandbox":
        seed_workspace(settings.workspace_dir, reset=True)  # fresh inbox and calendar dates on every start
    try:
        ws = await get_workstation()
        await ws.toolbox.call("search_documents", {"query": "warm up"})
    except Exception as exc:  # noqa: BLE001 - e.g. a missing API key; the UI will show the error instead
        print(f"Warm-up skipped: {exc}")


def render_pending(pending: list[dict]) -> str:
    parts = ["### ⏸️ Approval required", "The agent paused and wants to run:"]
    for action in pending:
        args = action["args"]
        if action["tool"] == "write_file":
            body = f"**write_file** → `{args.get('path')}`\n```\n{str(args.get('content', ''))[:1500]}\n```"
        elif action["tool"] == "add_note":
            body = f"**add_note** → *{args.get('title')}*\n\n> {str(args.get('body', ''))[:1500]}"
        elif action["tool"] == "send_email":
            body = (
                f"**✉️ send_email**\n\n**To:** {args.get('to')}  \n**Subject:** {args.get('subject')}\n\n"
                f"```text\n{str(args.get('body', ''))[:2000]}\n```"
            )
        elif action["tool"] in ("create_event", "update_event"):
            when = f"{args.get('start', '')} → {args.get('end', '')}".strip(" →")
            body = f"**📅 {action['tool']}** {args.get('event_id', '')}\n\n**{args.get('title', '')}**  \n{when}" + (
                f"  \nAttendees: {args['attendees']}" if args.get("attendees") else ""
            )
        elif action["tool"] == "delete_event":
            body = f"**🗑️ delete_event** `{args.get('event_id')}`"
        else:
            body = f"**{action['tool']}**\n```json\n{json.dumps(args, indent=2)[:1500]}\n```"
        parts.append(body)
    return "\n\n".join(parts)


def _view(history, board, pending_md=None, show_pending=None, box=None):
    """Bundle every output the chat handlers update, in one place."""
    return (
        history,
        gr.update() if box is None else box,
        board_ui.render_board(board),
        board_ui.render_log(board),
        board,
        gr.update() if pending_md is None else gr.update(value=pending_md),
        gr.update() if show_pending is None else gr.update(visible=show_pending),
    )


async def _run(stream, history: list, board: dict):
    """Drive one streamed graph run, yielding a UI frame after every agent step."""
    try:
        async for item in stream:
            if isinstance(item, TurnResult):
                if item.status == "needs_approval":
                    board = board_ui.mark_waiting(board, item.pending)
                    yield _view(history, board, render_pending(item.pending), True)
                else:
                    board = board_ui.finish(board)
                    history = history + [{"role": "assistant", "content": item.answer or "(no answer)"}]
                    yield _view(history, board, "", False)
                return
            board = board_ui.apply_step(board, item)
            yield _view(history, board)
    except Exception as exc:  # noqa: BLE001 - surface provider / rate-limit errors in the UI
        board = board_ui.fail(board, f"{type(exc).__name__}: {exc}")
        history = history + [{"role": "assistant", "content": f"⚠️ {type(exc).__name__}: {exc}"}]
        yield _view(history, board, "", False)


async def on_send(message: str, history: list, board: dict, thread_id: str, turns: int):
    message = (message or "").strip()
    if not message:
        yield (*_view(history, board), turns)
        return
    if turns >= MAX_TURNS_PER_SESSION:
        history = history + [{"role": "assistant", "content": "Demo limit reached for this session. Refresh the page."}]
        yield (*_view(history, board), turns)
        return
    history = history + [{"role": "user", "content": message}]
    board = board_ui.start_turn(board, message)
    yield (*_view(history, board, "", False, box=""), turns + 1)
    ws = await get_workstation()
    async for frame in _run(ws.stream(thread_id, message=message), history, board):
        yield (*frame, turns + 1)


async def _decide(approved: bool, history: list, board: dict, thread_id: str):
    ws = await get_workstation()
    yield _view(history, board, "", False)
    async for frame in _run(ws.stream(thread_id, approved=approved), history, board):
        yield frame


async def on_approve(history: list, board: dict, thread_id: str):
    async for frame in _decide(True, history, board, thread_id):
        yield frame


async def on_reject(history: list, board: dict, thread_id: str):
    async for frame in _decide(False, history, board, thread_id):
        yield frame


def list_workspace() -> str:
    from workstation.tools.files import list_files

    return "\n".join(f"- `{p}`" for p in list_files(settings.workspace_dir))


async def on_reset():
    seed_workspace(settings.workspace_dir, reset=True)
    board = board_ui.new_board()
    return (
        list_workspace(),
        [],
        board,
        board_ui.render_board(board),
        board_ui.render_log(board),
        Workstation.new_thread(),
        gr.update(visible=False),
        0,
    )


CSS = (
    board_ui.BOARD_CSS
    + """
#pending {border: 2px solid #f59e0b; border-radius: 14px; padding: 12px; animation: wsbAmber 1.2s infinite;}
#hero h1 {margin-bottom: 4px;}
.ws-badges {display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 2px;}
.ws-badge {font-size:12px; padding:4px 10px; border-radius:999px; border:1px solid rgba(148,163,184,.3);}
.ws-badge.local {background:rgba(52,211,153,.12); color:#10b981; border-color:rgba(52,211,153,.4);}
.ws-badge.cloud {background:rgba(245,158,11,.12); color:#d97706; border-color:rgba(245,158,11,.4);}
footer {display: none !important;}
"""
)


def hero_html() -> str:
    if settings.google_mode == "live":
        mail_badge = "📬 Connected to your Gmail and Google Calendar"
    else:
        mail_badge = "🧪 Sandbox inbox and calendar (emails go to an outbox, never sent)"
    if settings.llm_provider == "ollama":
        privacy = '<span class="ws-badge local">🔒 100% local · Ollama · nothing leaves this machine</span>'
    else:
        privacy = (
            f'<span class="ws-badge cloud">☁️ Public demo on the free {settings.llm_provider} API. '
            "Clone the repo to run it 100% locally with Ollama</span>"
        )
    return f"""
    <div id="hero">
      <h1>🖥️ Local AI Agent Workstation</h1>
      <div>A LangGraph supervisor assigns your task to a <b>Researcher</b>, <b>Outreach</b> or <b>Day planner</b> agent.
      They work through MCP tools (FastMCP) for web research, email, calendar and ChromaDB document search, and
      <b>pause for your approval</b> before sending an email, changing your calendar or writing a file.</div>
      <div class="ws-badges">{privacy}
        <span class="ws-badge">🧠 {settings.llm_provider}:{settings.resolved_model}</span>
        <span class="ws-badge">📚 Embeddings always local (ONNX)</span>
        <span class="ws-badge">{mail_badge}</span>
        <a class="ws-badge" href="{REPO_URL}" target="_blank">⭐ Source on GitHub</a>
      </div>
    </div>"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Local AI Agent Workstation") as demo:
        gr.HTML(hero_html())
        thread_id = gr.State(Workstation.new_thread)
        board = gr.State(board_ui.new_board)
        turns = gr.State(0)
        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                board_html = gr.HTML(board_ui.render_board(board_ui.new_board()), elem_id="board")
                gr.Markdown("#### Live activity")
                log_html = gr.HTML(board_ui.render_log(board_ui.new_board()), elem_id="activity")
            with gr.Column(scale=5):
                with gr.Group(visible=False, elem_id="pending") as pending_box:
                    pending_md = gr.Markdown()
                    with gr.Row():
                        approve = gr.Button("✅ Approve", variant="primary")
                        reject = gr.Button("⛔ Reject", variant="stop")
                chat = gr.Chatbot(height=430, label="Conversation", show_label=False)
                with gr.Row():
                    box = gr.Textbox(
                        placeholder="Give the agents a task…",
                        scale=5,
                        show_label=False,
                        autofocus=True,
                    )
                    send = gr.Button("Send", variant="primary", scale=1)
                gr.Examples(EXAMPLES, inputs=box, label="Try a task")
        with gr.Accordion("🗂️ Sandbox workspace (everything the agents can touch)", open=False):
            files_md = gr.Markdown(list_workspace)
            with gr.Row():
                refresh = gr.Button("Refresh")
                reset = gr.Button("Reset sandbox")

        view = [chat, box, board_html, log_html, board, pending_md, pending_box]
        send_args = dict(
            fn=on_send, inputs=[box, chat, board, thread_id, turns], outputs=[*view, turns], show_progress="hidden"
        )
        send.click(**send_args)
        box.submit(**send_args)
        approve.click(on_approve, [chat, board, thread_id], view, show_progress="hidden")
        reject.click(on_reject, [chat, board, thread_id], view, show_progress="hidden")
        refresh.click(list_workspace, outputs=files_md)
        reset.click(on_reset, outputs=[files_md, chat, board, board_html, log_html, thread_id, pending_box, turns])
    return demo


# The agent board is designed for a dark page, so default the whole app to dark mode.
DARK_MODE_JS = "() => { document.body.classList.add('dark'); }"
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate", font=gr.themes.GoogleFont("Inter"))

if __name__ == "__main__":
    asyncio.run(warm_up())
    build_ui().queue(default_concurrency_limit=4).launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        css=CSS,
        theme=THEME,
        js=DARK_MODE_JS,
    )
