"""Gradio web UI. Runs locally (`python app.py`) and as the hosted public demo."""

from __future__ import annotations

import asyncio
import html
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
    ("📅", "Tomorrow's schedule", "What's on my calendar tomorrow?"),
    ("🗓️", "Book a mock interview", "Find a free 30-minute slot on Thursday and book 'Mock interview practice'."),
    ("📥", "Triage my inbox", "Summarise my unread emails and tell me what needs a reply."),
    (
        "✉️",
        "Reply to the recruiter",
        "Reply to the Contoso recruiter with three times I'm free next week for the interview.",
    ),
    ("🔎", "Fact-check with sources", "When was the Model Context Protocol announced, and by whom? Cite sources."),
    (
        "📝",
        "Research and save a report",
        "Research what LangGraph interrupts are and save a short report to reports/langgraph.md.",
    ),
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


def _esc(text) -> str:
    return html.escape(str(text), quote=True)


def render_pending(pending: list[dict]) -> str:
    items = []
    for action in pending:
        tool, args = action["tool"], action["args"]
        if tool == "send_email":
            body = (
                f'<div class="ap-kv"><span>To</span><b>{_esc(args.get("to", ""))}</b></div>'
                f'<div class="ap-kv"><span>Subject</span><b>{_esc(args.get("subject", ""))}</b></div>'
                f'<pre class="ap-body">{_esc(str(args.get("body", ""))[:2000])}</pre>'
            )
            label = "✉️ Send email"
        elif tool in ("create_event", "update_event"):
            when = f"{args.get('start', '')} → {args.get('end', '')}".strip(" →").replace("T", " ")
            body = f'<div class="ap-event"><b>{_esc(args.get("title", "") or args.get("event_id", ""))}</b>'
            body += f"<span>{_esc(when)}</span>" if when else ""
            body += f"<span>👥 {_esc(args['attendees'])}</span>" if args.get("attendees") else ""
            body += "</div>"
            label = "📅 Create event" if tool == "create_event" else "📅 Update event"
        elif tool == "delete_event":
            body = f'<div class="ap-event"><b>Event {_esc(args.get("event_id", ""))}</b><span>will be cancelled</span></div>'
            label = "🗑️ Cancel event"
        elif tool == "write_file":
            body = f'<div class="ap-kv"><span>File</span><b>{_esc(args.get("path", ""))}</b></div>'
            body += f'<pre class="ap-body">{_esc(str(args.get("content", ""))[:1500])}</pre>'
            label = "📝 Write file"
        elif tool == "add_note":
            body = f'<div class="ap-kv"><span>Note</span><b>{_esc(args.get("title", ""))}</b></div>'
            body += f'<pre class="ap-body">{_esc(str(args.get("body", ""))[:1500])}</pre>'
            label = "🗒️ Save note"
        else:
            body = f'<pre class="ap-body">{_esc(json.dumps(args, indent=2)[:1500])}</pre>'
            label = tool
        items.append(f'<div class="ap-item"><div class="ap-tool">{label}<code>{_esc(tool)}</code></div>{body}</div>')
    return f"""<div class="ap">
      <div class="ap-head"><span class="ap-badge">⏸ Approval required</span>
      <span class="ap-sub">The agent paused. Nothing happens until you decide.</span></div>
      {"".join(items)}</div>"""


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


APP_CSS = """
:root, .dark, body, .gradio-container {
  --ws-bg: #07080d; --ws-line: rgba(255,255,255,.08); --ws-txt: #e6e8ef; --ws-dim: #8b90a3;
  --body-background-fill: transparent !important; --background-fill-primary: transparent !important;
  --background-fill-secondary: rgba(255,255,255,.03) !important; --block-background-fill: transparent !important;
  --block-border-color: transparent !important; --block-border-width: 0px !important; --block-shadow: none !important;
  --panel-background-fill: transparent !important; --border-color-primary: rgba(255,255,255,.08) !important;
  --input-background-fill: rgba(255,255,255,.04) !important; --input-border-color: rgba(255,255,255,.1) !important;
  --input-background-fill-focus: rgba(255,255,255,.06) !important; --body-text-color: #e6e8ef !important;
  --block-label-text-color: #8b90a3 !important; --color-accent-soft: rgba(129,140,248,.15) !important;
  --font: 'Inter', system-ui, sans-serif !important; --font-mono: 'JetBrains Mono', ui-monospace, monospace !important;
}
html, body { background: var(--ws-bg) !important; }
body::before { content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background:
    radial-gradient(700px 420px at 12% -8%, rgba(99,102,241,.28), transparent 60%),
    radial-gradient(620px 380px at 92% 4%, rgba(56,189,248,.16), transparent 60%),
    radial-gradient(800px 500px at 50% 110%, rgba(168,85,247,.12), transparent 60%); }
body::after { content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: .5;
  background-image: radial-gradient(rgba(255,255,255,.07) 1px, transparent 1px); background-size: 22px 22px;
  -webkit-mask-image: linear-gradient(180deg, #000, transparent 75%); mask-image: linear-gradient(180deg, #000, transparent 75%); }
.gradio-container { position: relative; z-index: 1; max-width: 1360px !important; width: 100% !important; min-width: 0 !important; margin: 0 auto !important; box-sizing: border-box;
  padding: 0 20px 40px !important; font-family: 'Inter', system-ui, sans-serif !important; color: var(--ws-txt); }
footer { display: none !important; }
#board, #activity, #board .prose, #activity .prose, #board .html-container { min-width: 0 !important; max-width: 100% !important; }
.block, .form, .gr-group { background: transparent !important; border: 0 !important; box-shadow: none !important; }

/* nav + hero */
.ws-nav { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 18px 0 8px; }
.ws-brand { display: flex; align-items: center; gap: 12px; }
.ws-logo { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 19px;
  background: linear-gradient(135deg, #6366f1, #22d3ee); box-shadow: 0 8px 24px -8px #6366f1, inset 0 1px 0 rgba(255,255,255,.35); }
.ws-brand-name { font: 600 16px/1.1 'Inter', sans-serif; letter-spacing: -.02em; color: #fff; }
.ws-brand-sub { font-size: 12px; color: var(--ws-dim); }
.ws-nav-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: flex-end; min-width: 0; max-width: 100%; }
.ws-pill { display: inline-flex; align-items: center; gap: 7px; font-size: 12px; padding: 6px 11px; border-radius: 999px;
  border: 1px solid var(--ws-line); background: rgba(255,255,255,.04); color: #c9ccd8; text-decoration: none !important; white-space: nowrap; }
.ws-pill i { width: 7px; height: 7px; border-radius: 50%; background: #34d399; box-shadow: 0 0 10px #34d399; }
.ws-pill.cloud i { background: #fbbf24; box-shadow: 0 0 10px #fbbf24; }
.ws-pill.gh { background: #f5f5f7; color: #0b0d14 !important; border-color: #fff; font-weight: 600; }
.ws-pill.gh:hover { background: #fff; }
.ws-hero { padding: 34px 0 22px; display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 28px; align-items: end; }
.ws-eyebrow { display: inline-flex; gap: 8px; align-items: center; font-size: 12px; color: #c7d2fe; padding: 5px 11px 5px 6px;
  border-radius: 999px; background: rgba(99,102,241,.12); border: 1px solid rgba(129,140,248,.3); margin-bottom: 16px; }
.ws-eyebrow b { background: #6366f1; color: #fff; border-radius: 999px; padding: 2px 8px; font-weight: 600; font-size: 11px; }
.ws-h1 { font: 700 clamp(30px, 4.2vw, 50px)/1.04 'Inter', sans-serif; letter-spacing: -.035em; margin: 0; color: #fff; }
.ws-h1 span { background: linear-gradient(90deg, #a5b4fc, #67e8f9 45%, #c4b5fd); -webkit-background-clip: text; background-clip: text; color: transparent; }
.ws-lede { color: var(--ws-dim); font-size: 15.5px; line-height: 1.6; margin: 14px 0 0; max-width: 620px; }
.ws-lede b { color: #e6e8ef; font-weight: 500; }
.ws-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
.ws-stat { padding: 14px 16px; border-radius: 16px; border: 1px solid var(--ws-line);
  background: linear-gradient(180deg, rgba(255,255,255,.05), rgba(255,255,255,.015)); }
.ws-stat b { display: block; font: 700 26px/1 'Inter', sans-serif; letter-spacing: -.03em; color: #fff; }
.ws-stat span { font-size: 12px; color: var(--ws-dim); }
.ws-note { grid-column: 1 / -1; font-size: 12px; color: var(--ws-dim); padding: 10px 14px; border-radius: 12px;
  border: 1px dashed rgba(255,255,255,.12); background: rgba(255,255,255,.02); }

/* right-hand chat panel */
#chatpanel { border-radius: 20px !important; border: 1px solid var(--ws-line) !important; padding: 16px !important;
  background: linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.015)) !important;
  box-shadow: 0 1px 0 rgba(255,255,255,.06) inset, 0 30px 60px -30px rgba(0,0,0,.6) !important; gap: 12px !important; }
.ws-panel-head { display: flex; justify-content: space-between; align-items: center; font: 600 13px Inter, sans-serif;
  letter-spacing: .14em; text-transform: uppercase; color: var(--ws-dim); padding: 2px 2px 0; }
.ws-panel-head span:last-child { letter-spacing: 0; text-transform: none; font-weight: 400; font-size: 12px; }
#chat { background: rgba(0,0,0,.22) !important; border: 1px solid var(--ws-line) !important; border-radius: 16px !important; }
#chat .message .message { background: none !important; border: 0 !important; padding: 0 !important; border-radius: 0 !important; }
#chat .role > .message { border-radius: 16px !important; font-size: 14.5px !important; line-height: 1.55 !important; padding: 10px 14px !important;
  border: 1px solid var(--ws-line) !important; box-shadow: none !important; }
#chat .user-row .role > .message { background: linear-gradient(135deg, #6366f1, #7c3aed) !important; color: #fff !important; border-color: transparent !important;
  border-bottom-right-radius: 6px !important; }
#chat .bot-row .role > .message { background: rgba(255,255,255,.05) !important; color: #e6e8ef !important; border-bottom-left-radius: 6px !important; }
#chat .message * { color: inherit; }
#chat .icon-button-wrapper, #chat .message-buttons { opacity: .5; }
#composer { gap: 8px !important; align-items: stretch !important; background: rgba(0,0,0,.25); border: 1px solid var(--ws-line);
  border-radius: 16px; padding: 6px !important; transition: border-color .2s, box-shadow .2s; }
#composer:focus-within { border-color: rgba(129,140,248,.6); box-shadow: 0 0 0 4px rgba(99,102,241,.15); }
#composer textarea { background: transparent !important; border: 0 !important; box-shadow: none !important; font-size: 14.5px !important; color: #fff !important; }
#composer .block, #composer label, #composer .wrap { background: transparent !important; border: 0 !important; box-shadow: none !important; padding: 0 !important; }
#send { min-width: 92px !important; border-radius: 12px !important; border: 0 !important; font-weight: 600 !important; color: #fff !important;
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; box-shadow: 0 8px 20px -8px #6366f1 !important; }
#send:hover { filter: brightness(1.12); }
.ws-chips { gap: 8px !important; flex-wrap: wrap !important; }
.ws-chips button { flex: 0 1 auto !important; min-width: 0 !important; width: auto !important; border-radius: 999px !important; font-size: 12.5px !important;
  font-weight: 500 !important; padding: 7px 13px !important; background: rgba(255,255,255,.04) !important; color: #c9ccd8 !important;
  border: 1px solid var(--ws-line) !important; box-shadow: none !important; transition: all .2s !important; }
.ws-chips button:hover { background: rgba(129,140,248,.14) !important; border-color: rgba(129,140,248,.45) !important; color: #fff !important; transform: translateY(-1px); }
.ws-label { font: 600 12px Inter, sans-serif; letter-spacing: .14em; text-transform: uppercase; color: var(--ws-dim); margin: 6px 2px 0; }

/* approval card */
#pending { border-radius: 20px !important; padding: 16px !important; gap: 12px !important;
  background: linear-gradient(180deg, rgba(245,158,11,.12), rgba(245,158,11,.03)) !important;
  border: 1px solid rgba(245,158,11,.55) !important; animation: wsAmber 1.6s infinite; }
#pending > *, #pending .styler, #pending .block { background: transparent !important; border: 0 !important; box-shadow: none !important; }
.ap-head { display: flex; flex-direction: column; gap: 4px; margin-bottom: 10px; }
.ap-badge { font: 600 15px Inter, sans-serif; color: #fde68a; }
.ap-sub { font-size: 12.5px; color: #c9b27a; }
.ap-item { background: rgba(0,0,0,.3); border: 1px solid rgba(255,255,255,.08); border-radius: 14px; padding: 12px 14px; margin-top: 8px; }
.ap-tool { display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 14px; color: #fff; margin-bottom: 8px; }
.ap-tool code { font: 11px 'JetBrains Mono', monospace; color: #fbbf24; background: rgba(245,158,11,.12); padding: 2px 7px; border-radius: 6px; }
.ap-kv { display: grid; grid-template-columns: 70px 1fr; gap: 8px; font-size: 13px; padding: 3px 0; }
.ap-kv span { color: var(--ws-dim); } .ap-kv b { color: #fff; font-weight: 500; word-break: break-word; }
.ap-body { margin: 8px 0 0; white-space: pre-wrap; font: 12.5px/1.55 'JetBrains Mono', monospace; color: #d5d8e2;
  background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.06); border-radius: 10px; padding: 10px 12px; max-height: 220px; overflow: auto; }
.ap-event { display: flex; flex-direction: column; gap: 3px; font-size: 13px; color: var(--ws-dim); }
.ap-event b { color: #fff; font-size: 15px; font-weight: 600; }
#approve, #reject { border-radius: 12px !important; font-weight: 600 !important; border: 0 !important; }
#approve { background: linear-gradient(135deg, #10b981, #34d399) !important; color: #04140d !important; box-shadow: 0 8px 22px -8px #10b981 !important; }
#reject { background: rgba(248,113,113,.1) !important; color: #fca5a5 !important; border: 1px solid rgba(248,113,113,.35) !important; }

/* workspace drawer + footer */
#drawer { margin-top: 18px; border: 1px solid var(--ws-line) !important; border-radius: 16px !important; background: rgba(255,255,255,.02) !important; }
#drawer button { color: #c9ccd8 !important; }
#drawer code { font-size: 12px; }
.ws-ghost button, button.ws-ghost { background: rgba(255,255,255,.05) !important; border: 1px solid var(--ws-line) !important; color: #c9ccd8 !important; border-radius: 10px !important; }
.ws-foot { text-align: center; font-size: 12px; color: #5d6275; padding: 26px 0 0; }
.ws-foot a { color: #8b90a3 !important; }
@keyframes wsAmber { 0% { box-shadow: 0 0 0 0 rgba(245,158,11,.4); } 100% { box-shadow: 0 0 0 14px rgba(245,158,11,0); } }
@media (max-width: 900px) {
  .ws-hero { grid-template-columns: 1fr; padding-top: 20px; gap: 18px; }
  .ws-nav { flex-direction: column; align-items: stretch; }
  .ws-nav-right { justify-content: flex-start; }
  .gradio-container { padding: 0 14px 32px !important; }
  #main { flex-direction: column !important; }
  #main > .column, #rightcol, #chatpanel { width: 100% !important; min-width: 0 !important; max-width: 100% !important; flex: none !important; }
  #rightcol { order: -1; }
  #chat { height: 360px !important; }
}
"""

CSS = board_ui.BOARD_CSS + APP_CSS

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
"""


def nav_html() -> str:
    if settings.llm_provider == "ollama":
        mode = f'<span class="ws-pill"><i></i>Local · Ollama · {settings.resolved_model}</span>'
    else:
        mode = f'<span class="ws-pill cloud"><i></i>Cloud demo · {settings.resolved_model}</span>'
    data = "Your Gmail + Calendar" if settings.google_mode == "live" else "Sandbox inbox + calendar"
    return f"""
    <div class="ws-nav">
      <div class="ws-brand"><div class="ws-logo">✦</div>
        <div><div class="ws-brand-name">Local AI Agent Workstation</div><div class="ws-brand-sub">Researcher · Outreach · Day planner</div></div></div>
      <div class="ws-nav-right">{mode}<span class="ws-pill">🧪 {data}</span>
        <a class="ws-pill gh" href="{REPO_URL}" target="_blank">★ GitHub</a></div>
    </div>"""


def hero_html() -> str:
    if settings.google_mode == "live":
        note = "Connected to your Gmail and Google Calendar. Every send and calendar change still needs your approval."
    else:
        note = (
            "Demo mode: the inbox, calendar and documents are sample data, and emails go to a sandbox outbox. "
            "Web research is real. Clone the repo to run it 100% locally with Ollama and your own accounts."
        )
    return f"""
    <div class="ws-hero">
      <div>
        <div class="ws-eyebrow"><b>New</b> Researcher · Outreach · Day planner</div>
        <h1 class="ws-h1">Your AI team,<br><span>with you in the loop.</span></h1>
        <p class="ws-lede">A <b>LangGraph supervisor</b> hands each task to a specialist agent. Agents work through
        <b>MCP tools</b> for the web, email, calendar and your documents, and <b>pause for your approval</b> before
        anything is sent, booked or written.</p>
      </div>
      <div class="ws-stats">
        <div class="ws-stat"><b>3</b><span>specialist agents</span></div>
        <div class="ws-stat"><b>15</b><span>MCP tools</span></div>
        <div class="ws-stat"><b>96%</b><span>eval task success</span></div>
        <div class="ws-note">{note}</div>
      </div>
    </div>"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Local AI Agent Workstation") as demo:
        gr.HTML(nav_html())
        gr.HTML(hero_html())
        thread_id = gr.State(Workstation.new_thread)
        board = gr.State(board_ui.new_board)
        turns = gr.State(0)
        with gr.Row(equal_height=False, elem_id="main"):
            with gr.Column(scale=7, min_width=320):
                board_html = gr.HTML(board_ui.render_board(board_ui.new_board()), elem_id="board")
                log_html = gr.HTML(board_ui.render_log(board_ui.new_board()), elem_id="activity")
            with gr.Column(scale=5, min_width=320, elem_id="rightcol"):
                with gr.Group(visible=False, elem_id="pending") as pending_box:
                    pending_md = gr.HTML()
                    with gr.Row():
                        approve = gr.Button("Approve", elem_id="approve")
                        reject = gr.Button("Reject", elem_id="reject")
                with gr.Column(elem_id="chatpanel"):
                    gr.HTML('<div class="ws-panel-head"><span>Conversation</span><span>Enter to send</span></div>')
                    chat = gr.Chatbot(height=440, show_label=False, elem_id="chat")
                    with gr.Row(elem_id="composer"):
                        box = gr.Textbox(
                            placeholder="Ask the agents to research, email or plan…",
                            scale=5,
                            show_label=False,
                            autofocus=True,
                            lines=1,
                            max_lines=4,
                            container=False,
                        )
                        send = gr.Button("Send ↑", scale=1, elem_id="send")
                    gr.HTML('<div class="ws-label">Try a task</div>')
                    with gr.Row(elem_classes="ws-chips"):
                        for icon, label, prompt in EXAMPLES:
                            gr.Button(f"{icon} {label}", size="sm").click(lambda p=prompt: p, outputs=box)
        with gr.Accordion("🗂️  Sandbox workspace: everything the agents can touch", open=False, elem_id="drawer"):
            files_md = gr.Markdown(list_workspace)
            with gr.Row():
                refresh = gr.Button("Refresh", size="sm", elem_classes="ws-ghost")
                reset = gr.Button("Reset sandbox", size="sm", elem_classes="ws-ghost")
        gr.HTML(
            f'<div class="ws-foot">Built with LangGraph · FastMCP · ChromaDB · Gradio · '
            f'<a href="{REPO_URL}" target="_blank">Source on GitHub</a></div>'
        )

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
THEME = gr.themes.Base(primary_hue="indigo", neutral_hue="slate", font=gr.themes.GoogleFont("Inter"))

if __name__ == "__main__":
    asyncio.run(warm_up())
    build_ui().queue(default_concurrency_limit=4).launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        css=CSS,
        theme=THEME,
        js=DARK_MODE_JS,
        head=HEAD,
    )
