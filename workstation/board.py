"""Live "agent board" for the web UI.

The board is a plain dict updated from the graph's streamed steps (``apply_step``) and rendered
to HTML (``render_board``). Keeping it free of Gradio makes the state machine easy to test.
"""

from __future__ import annotations

import html
import json
import time
from copy import deepcopy

AGENTS: dict[str, dict[str, str]] = {
    "research": {"icon": "🔎", "name": "Researcher", "color": "#38bdf8", "role": "Searches the web, cites sources"},
    "outreach": {"icon": "✉️", "name": "Outreach", "color": "#c084fc", "role": "Reads and sends email"},
    "planner": {"icon": "📅", "name": "Day planner", "color": "#34d399", "role": "Manages your calendar"},
}
MCP_TOOLS = [
    "web_search", "fetch_page", "search_emails", "read_email", "send_email", "list_events",
    "find_free_slots", "create_event", "update_event", "delete_event", "search_documents",
    "list_files", "read_file", "write_file", "add_note",
]  # fmt: skip
GATED_TOOLS = {"send_email", "create_event", "update_event", "delete_event", "write_file", "add_note"}

STATUS_LABEL = {
    "idle": "Idle",
    "thinking": "Thinking…",
    "tool": "Using tools",
    "waiting": "Needs your approval",
    "done": "Done",
    "error": "Error",
}


def new_board() -> dict:
    return {
        "task": "",
        "supervisor": "idle",
        "reason": "",
        "route": None,
        "agents": {key: {"status": "idle", "detail": a["role"], "tools": [], "done": 0} for key, a in AGENTS.items()},
        "approval": "idle",
        "approval_detail": "Sending, calendar changes and file writes pause here for you",
        "hot_tools": [],
        "log": [],
    }


def _log(board: dict, icon: str, text: str) -> None:
    board["log"].append({"t": time.strftime("%H:%M:%S"), "icon": icon, "text": text})
    board["log"] = board["log"][-60:]


def start_turn(board: dict, message: str) -> dict:
    board = deepcopy(board)
    board.update(task=message, supervisor="routing", reason="", route=None, approval="idle", hot_tools=[])
    board["approval_detail"] = "Sending, calendar changes and file writes pause here for you"
    for key, agent in board["agents"].items():
        agent.update(status="idle", detail=AGENTS[key]["role"], tools=[])
    _log(board, "📨", f"New task: {message[:120]}")
    return board


def apply_step(board: dict, step: dict) -> dict:
    board = deepcopy(board)
    node, route = step["node"], board.get("route")
    for event in step.get("events", []):
        kind = event["type"]
        if kind == "route":
            route = board["route"] = event["agent"]
            board.update(supervisor="assigned", reason=event.get("reason", ""))
            board["agents"][route].update(status="thinking", detail="Reading the task and planning")
            _log(board, "🧭", f"Supervisor assigned the task to {AGENTS[route]['name']}: {event.get('reason', '')}")
        elif kind == "tool_call":
            agent = board["agents"][event["agent"]]
            agent["tools"].append({"name": event["tool"], "ok": event["ok"]})
            agent.update(status="thinking", detail=f"Read the result of {event['tool']}")
            mark = "✅" if event["ok"] else "⚠️"
            args = json.dumps(event["args"])[:90]
            _log(board, mark, f"{AGENTS[event['agent']]['name']} ran {event['tool']} {args}")
        elif kind == "approval":
            board["approval"] = "approved" if event["approved"] else "rejected"
            verdict = "approved" if event["approved"] else "rejected"
            board["approval_detail"] = f"You {verdict}: {', '.join(event['actions'])}"
            _log(board, "🧑", f"You {verdict} {', '.join(event['actions'])}")
            if route and not event["approved"]:
                board["agents"][route].update(status="thinking", detail="Action rejected, rethinking")
    if node in AGENTS and route:
        agent = board["agents"][route]
        if step.get("planned"):
            board["hot_tools"] = step["planned"]
            agent.update(status="tool", detail="Calling " + ", ".join(step["planned"]))
            _log(board, "🔌", f"{AGENTS[route]['name']} calls MCP tools: {', '.join(step['planned'])}")
        else:
            board["hot_tools"] = []
            agent.update(status="done", detail="Answer ready")
    return board


def mark_waiting(board: dict, pending: list[dict]) -> dict:
    board = deepcopy(board)
    tools = [p["tool"] for p in pending]
    board.update(approval="waiting", approval_detail="Waiting for you: " + ", ".join(tools), hot_tools=tools)
    if board.get("route"):
        board["agents"][board["route"]].update(status="waiting", detail="Paused until you approve " + ", ".join(tools))
    _log(board, "⏸️", f"Paused for approval: {', '.join(tools)}")
    return board


def finish(board: dict) -> dict:
    board = deepcopy(board)
    board.update(supervisor="idle", hot_tools=[])
    if board.get("route"):
        agent = board["agents"][board["route"]]
        agent.update(status="done", detail="Answer delivered")
        agent["done"] += 1
        _log(board, "🏁", f"{AGENTS[board['route']]['name']} finished the task")
    return board


def fail(board: dict, message: str) -> dict:
    board = deepcopy(board)
    board["supervisor"] = "idle"
    if board.get("route"):
        board["agents"][board["route"]].update(status="error", detail=message[:120])
    _log(board, "⚠️", message[:200])
    return board


# --------------------------------------------------------------------------- rendering


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def render_board(board: dict) -> str:
    route = board.get("route")
    sup_state = board["supervisor"]
    sup_label = {"idle": "Waiting for a task", "routing": "Routing the task…", "assigned": "Task assigned"}[sup_state]
    task = _esc(board["task"]) if board["task"] else "Send a message or pick an example to see the agents work."
    reason = f'<div class="wsb-reason">{_esc(board["reason"])}</div>' if board["reason"] else ""

    # Connector lines from the supervisor to each agent card.
    xs = {"research": 16.7, "outreach": 50, "planner": 83.3}
    lines = []
    for key, x in xs.items():
        active = key == route and sup_state != "idle"
        color = AGENTS[key]["color"] if active else "rgba(148,163,184,.28)"
        cls = "wsb-flow" if active and board["agents"][key]["status"] not in ("done",) else ""
        lines.append(
            f'<line x1="50" y1="0" x2="{x}" y2="100" stroke="{color}" stroke-width="{3 if active else 2}" '
            f'vector-effect="non-scaling-stroke" class="{cls}"/>'
        )
    svg = f'<svg class="wsb-wires" viewBox="0 0 100 100" preserveAspectRatio="none">{"".join(lines)}</svg>'

    cards = []
    for key, meta in AGENTS.items():
        agent = board["agents"][key]
        status = agent["status"]
        chips = "".join(
            f'<span class="wsb-chip {"ok" if t["ok"] else "bad"}">{_esc(t["name"])}</span>' for t in agent["tools"][-6:]
        )
        cards.append(f"""
        <div class="wsb-card st-{status} {"is-active" if key == route else ""}" style="--c:{meta["color"]}">
          <div class="wsb-avatar"><span>{meta["icon"]}</span></div>
          <div class="wsb-name">{meta["name"]}</div>
          <div class="wsb-pill">{STATUS_LABEL[status]}</div>
          <div class="wsb-detail">{_esc(agent["detail"])}</div>
          <div class="wsb-chips">{chips}</div>
          <div class="wsb-count">✓ {agent["done"]} task{"s" if agent["done"] != 1 else ""} completed</div>
        </div>""")

    hot = set(board.get("hot_tools", []))
    tools = "".join(
        f'<span class="wsb-tool {"hot" if t in hot else ""} {"gated" if t in GATED_TOOLS else ""}">'
        f"{'🔒 ' if t in GATED_TOOLS else ''}{t}</span>"
        for t in MCP_TOOLS
    )
    gate = board["approval"]
    gate_label = {"idle": "Standing by", "waiting": "Waiting for you", "approved": "Approved", "rejected": "Rejected"}[
        gate
    ]

    return f"""
    <div class="wsb">
      <div class="wsb-task"><span class="wsb-k">TASK</span> {task}</div>
      <div class="wsb-sup st-{sup_state}">
        <div class="wsb-sup-icon">🧭</div>
        <div><div class="wsb-sup-name">Supervisor <span class="wsb-dim">LangGraph router</span></div>
        <div class="wsb-sup-state">{sup_label}</div>{reason}</div>
      </div>
      {svg}
      <div class="wsb-agents">{"".join(cards)}</div>
      <div class="wsb-bottom">
        <div class="wsb-gate g-{gate}">
          <div class="wsb-gate-icon">🛡️</div>
          <div><div class="wsb-sup-name">Approval gate <span class="wsb-dim">human in the loop</span></div>
          <div class="wsb-gate-state">{gate_label}</div>
          <div class="wsb-reason">{_esc(board["approval_detail"])}</div></div>
        </div>
        <div class="wsb-mcp">
          <div class="wsb-sup-name">🔌 MCP server <span class="wsb-dim">FastMCP · 🔒 = needs approval</span></div>
          <div class="wsb-tools">{tools}</div>
        </div>
      </div>
    </div>"""


def render_log(board: dict) -> str:
    if not board["log"]:
        return '<div class="wsb-log"><div class="wsb-empty">Activity will stream here as the agents work.</div></div>'
    rows = "".join(
        f'<div class="wsb-row"><span class="wsb-t">{e["t"]}</span><span>{e["icon"]}</span>'
        f"<span>{_esc(e['text'])}</span></div>"
        for e in reversed(board["log"])
    )
    return f'<div class="wsb-log">{rows}</div>'


_RAW_CSS = """
.wsb{--bg:#0b1020;--panel:#111a2e;--line:rgba(148,163,184,.18);--txt:#e2e8f0;--dim:#94a3b8;
  background:radial-gradient(1200px 400px at 50% -10%,#1e293b 0,var(--bg) 60%);color:var(--txt);
  border:1px solid var(--line);border-radius:16px;padding:18px;font-family:Inter,system-ui,sans-serif}
.wsb *,.wsb-log *{color:inherit}
.wsb-k{font-size:11px;letter-spacing:.12em;color:#818cf8;font-weight:700;margin-right:8px}
.wsb-task{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:14px;
  margin-bottom:14px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.wsb-sup,.wsb-gate{display:flex;gap:12px;align-items:center;background:var(--panel);border:1px solid var(--line);
  border-radius:12px;padding:10px 14px;margin:0 auto;max-width:440px;transition:all .3s}
.wsb-sup-icon,.wsb-gate-icon{font-size:26px}
.wsb-sup-name{font-weight:700;font-size:14px}.wsb-dim{color:var(--dim);font-weight:400;font-size:12px;margin-left:4px}
.wsb-sup-state,.wsb-gate-state{font-size:13px;color:var(--dim)}
.wsb-reason{font-size:12px;color:var(--dim);margin-top:2px;max-width:520px}
.wsb-sup.st-routing{border-color:#818cf8;box-shadow:0 0 0 0 rgba(129,140,248,.6);animation:wsbPulse 1.4s infinite}
.wsb-sup.st-routing .wsb-sup-state{color:#a5b4fc}
.wsb-sup.st-assigned{border-color:rgba(129,140,248,.6)}
.wsb-wires{width:100%;height:46px;display:block}
.wsb-flow{stroke-dasharray:6 6;animation:wsbDash .6s linear infinite}
.wsb-agents{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.wsb-card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 12px;text-align:center;
  transition:all .3s;opacity:.72}
.wsb-card.is-active{opacity:1;border-color:var(--c);box-shadow:0 0 24px -6px var(--c)}
.wsb-avatar{width:58px;height:58px;margin:0 auto 8px;border-radius:50%;display:grid;place-items:center;font-size:28px;
  background:color-mix(in srgb,var(--c) 18%,transparent);border:2px solid color-mix(in srgb,var(--c) 55%,transparent);
  position:relative}
.wsb-card.st-thinking .wsb-avatar::after,.wsb-card.st-tool .wsb-avatar::after{content:"";position:absolute;inset:-7px;
  border-radius:50%;border:3px solid transparent;border-top-color:var(--c);border-right-color:var(--c);
  animation:wsbSpin .9s linear infinite}
.wsb-card.st-waiting .wsb-avatar{animation:wsbAmber 1.2s infinite;border-color:#f59e0b}
.wsb-name{font-weight:700;font-size:14px}
.wsb-pill{display:inline-block;margin:6px 0;padding:2px 10px;border-radius:999px;font-size:11px;font-weight:600;
  background:rgba(148,163,184,.15);color:var(--dim)}
.st-thinking .wsb-pill,.st-tool .wsb-pill{background:color-mix(in srgb,var(--c) 22%,transparent);color:var(--c)}
.st-waiting .wsb-pill{background:rgba(245,158,11,.18);color:#fbbf24}
.st-done .wsb-pill{background:rgba(52,211,153,.16);color:#34d399}
.st-error .wsb-pill{background:rgba(248,113,113,.16);color:#f87171}
.wsb-detail{font-size:12px;color:var(--dim);min-height:32px}
.wsb-chips{display:flex;flex-wrap:wrap;gap:4px;justify-content:center;min-height:22px;margin:4px 0}
.wsb-chip{font:11px ui-monospace,monospace;padding:2px 6px;border-radius:6px;background:rgba(52,211,153,.12);color:#6ee7b7}
.wsb-chip.bad{background:rgba(248,113,113,.14);color:#fca5a5}
.wsb-count{font-size:11px;color:var(--dim)}
.wsb-bottom{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.6fr);gap:12px;margin-top:14px}
.wsb-gate{max-width:none;margin:0}
.wsb-gate.g-waiting{border-color:#f59e0b;animation:wsbAmber 1.2s infinite}.wsb-gate.g-waiting .wsb-gate-state{color:#fbbf24}
.wsb-gate.g-approved{border-color:#34d399}.wsb-gate.g-approved .wsb-gate-state{color:#34d399}
.wsb-gate.g-rejected{border-color:#f87171}.wsb-gate.g-rejected .wsb-gate-state{color:#f87171}
.wsb-mcp{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.wsb-tools{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}
.wsb-tool{font:11px ui-monospace,monospace;padding:3px 7px;border-radius:6px;border:1px solid var(--line);color:var(--dim);
  transition:all .3s}
.wsb-tool.gated{border-style:dashed}
.wsb-tool.hot{color:#0b1020;background:#a5b4fc;border-color:#a5b4fc;box-shadow:0 0 14px #818cf8}
.wsb-tool.hot.gated{background:#fbbf24;border-color:#fbbf24;box-shadow:0 0 14px #f59e0b}
.wsb-log{background:#0b1020;border:1px solid rgba(148,163,184,.18);border-radius:12px;padding:10px;max-height:260px;
  overflow:auto;font-size:13px;color:#e2e8f0}
.wsb-row{display:grid;grid-template-columns:64px 22px 1fr;gap:6px;padding:4px 2px;border-bottom:1px solid rgba(148,163,184,.08)}
.wsb-row:first-child{animation:wsbIn .4s ease}
.wsb-t{color:#64748b;font:12px ui-monospace,monospace}.wsb-empty{color:#94a3b8;padding:6px}
@keyframes wsbSpin{to{transform:rotate(360deg)}}
@keyframes wsbDash{to{stroke-dashoffset:-12}}
@keyframes wsbPulse{0%{box-shadow:0 0 0 0 rgba(129,140,248,.55)}100%{box-shadow:0 0 0 14px rgba(129,140,248,0)}}
@keyframes wsbAmber{0%{box-shadow:0 0 0 0 rgba(245,158,11,.55)}100%{box-shadow:0 0 0 14px rgba(245,158,11,0)}}
@keyframes wsbIn{from{opacity:0;transform:translateY(-4px)}to{opacity:1}}
@media (max-width:720px){#board .wsb-agents,#board .wsb-bottom{grid-template-columns:1fr}#board .wsb-wires{display:none}}
"""


def _scope(css: str, scope: str = ":is(#board,#activity) ") -> str:
    """Prefix every selector with an id scope so Gradio's theme styles can't override the board."""
    out, depth_keyframes = [], False
    for chunk in css.split("}"):
        if "{" not in chunk:
            out.append(chunk)
            continue
        head, body = chunk.rsplit("{", 1)
        if "@keyframes" in head:
            depth_keyframes = True
        if depth_keyframes or head.strip().startswith(("from", "to", "0%", "100%")):
            out.append(chunk)
            if not head.strip() and depth_keyframes:
                depth_keyframes = False
            continue
        at = ""
        if "@media" in head:
            at, head = head.split("{", 1)
            at += "{"
        selectors = ",".join(scope + sel.strip() for sel in head.split(",") if sel.strip())
        out.append(f"{at}{selectors}{{{body}")
    return "}".join(out)


BOARD_CSS = _scope(_RAW_CSS)
