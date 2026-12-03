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
    busy = sup_state != "idle" or any(a["status"] in ("thinking", "tool", "waiting") for a in board["agents"].values())
    task = _esc(board["task"]) if board["task"] else "Send a message or pick an example to watch the agents work."
    reason = f'<div class="wsb-reason">{_esc(board["reason"])}</div>' if board["reason"] else ""

    # Connector wires from the supervisor to each agent card.
    xs = {"research": 16.7, "outreach": 50, "planner": 83.3}
    defs, lines = [], []
    for key, x in xs.items():
        active = key == route and sup_state != "idle"
        color = AGENTS[key]["color"]
        defs.append(
            f'<linearGradient id="wg-{key}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="#818cf8"/><stop offset="1" stop-color="{color}"/></linearGradient>'
        )
        stroke = f"url(#wg-{key})" if active else "rgba(148,163,184,.16)"
        cls = "wsb-flow" if active and board["agents"][key]["status"] != "done" else ""
        path = f"M50 0 C50 55 {x} 45 {x} 100"
        lines.append(
            f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="{2.5 if active else 1.5}" '
            f'vector-effect="non-scaling-stroke" class="{cls}"/>'
        )
    svg = (
        f'<svg class="wsb-wires" viewBox="0 0 100 100" preserveAspectRatio="none">'
        f"<defs>{''.join(defs)}</defs>{''.join(lines)}</svg>"
    )

    cards = []
    for key, meta in AGENTS.items():
        agent = board["agents"][key]
        status = agent["status"]
        chips = "".join(
            f'<span class="wsb-chip {"ok" if t["ok"] else "bad"}">{_esc(t["name"])}</span>' for t in agent["tools"][-6:]
        )
        cards.append(f"""
        <div class="wsb-card st-{status} {"is-active" if key == route else ""}" style="--c:{meta["color"]}">
          <div class="wsb-card-top">
            <div class="wsb-avatar"><span>{meta["icon"]}</span></div>
            <div class="wsb-pill"><i></i>{STATUS_LABEL[status]}</div>
          </div>
          <div class="wsb-name">{meta["name"]}</div>
          <div class="wsb-detail">{_esc(agent["detail"])}</div>
          <div class="wsb-chips">{chips}</div>
          <div class="wsb-count"><b>{agent["done"]}</b> task{"s" if agent["done"] != 1 else ""} done</div>
        </div>""")

    hot = set(board.get("hot_tools", []))
    tools = "".join(
        f'<span class="wsb-tool {"hot" if t in hot else ""} {"gated" if t in GATED_TOOLS else ""}">'
        f"{'<em>🔒</em>' if t in GATED_TOOLS else ''}{t}</span>"
        for t in MCP_TOOLS
    )
    gate = board["approval"]
    gate_label = {"idle": "Standing by", "waiting": "Waiting for you", "approved": "Approved", "rejected": "Rejected"}[
        gate
    ]

    return f"""
    <div class="wsb">
      <div class="wsb-head">
        <div class="wsb-title">Mission control</div>
        <div class="wsb-live {"on" if busy else ""}"><i></i>{"Working" if busy else "Idle"}</div>
      </div>
      <div class="wsb-task"><span class="wsb-k">Task</span><span class="wsb-task-text">{task}</span></div>
      <div class="wsb-sup st-{sup_state}">
        <div class="wsb-node-icon">🧭</div>
        <div class="wsb-node-body"><div class="wsb-sup-name">Supervisor <span class="wsb-dim">LangGraph router</span></div>
        <div class="wsb-sup-state">{sup_label}</div>{reason}</div>
      </div>
      {svg}
      <div class="wsb-agents">{"".join(cards)}</div>
      <div class="wsb-bottom">
        <div class="wsb-gate g-{gate}">
          <div class="wsb-node-icon">🛡️</div>
          <div class="wsb-node-body"><div class="wsb-sup-name">Approval gate <span class="wsb-dim">human in the loop</span></div>
          <div class="wsb-gate-state">{gate_label}</div>
          <div class="wsb-reason">{_esc(board["approval_detail"])}</div></div>
        </div>
        <div class="wsb-mcp">
          <div class="wsb-sup-name">MCP server <span class="wsb-dim">FastMCP · {len(MCP_TOOLS)} tools · 🔒 needs approval</span></div>
          <div class="wsb-tools">{tools}</div>
        </div>
      </div>
    </div>"""


def render_log(board: dict) -> str:
    count = len(board["log"])
    head = f'<div class="wsb-log-head"><span>Live activity</span><span class="wsb-dim">{count} events</span></div>'
    if not board["log"]:
        body = '<div class="wsb-empty">Every routing decision, tool call and approval streams here.</div>'
    else:
        body = "".join(
            f'<div class="wsb-row"><span class="wsb-dot">{e["icon"]}</span>'
            f'<span class="wsb-text">{_esc(e["text"])}</span><span class="wsb-t">{e["t"]}</span></div>'
            for e in reversed(board["log"])
        )
    return f'<div class="wsb-log">{head}<div class="wsb-timeline">{body}</div></div>'


_RAW_CSS = """
.wsb{--panel:rgba(255,255,255,.035);--panel2:rgba(255,255,255,.06);--line:rgba(255,255,255,.08);--txt:#e6e8ef;
  --dim:#8b90a3;position:relative;color:var(--txt);font-family:Inter,system-ui,sans-serif;
  background:linear-gradient(180deg,rgba(255,255,255,.045),rgba(255,255,255,.015));
  border:1px solid var(--line);border-radius:20px;padding:20px;
  box-shadow:0 1px 0 rgba(255,255,255,.06) inset,0 30px 60px -30px rgba(0,0,0,.6)}
.wsb *,.wsb-log *{color:inherit;box-sizing:border-box}
.wsb-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px}
.wsb-title{font:600 13px/1 Inter,sans-serif;letter-spacing:.14em;text-transform:uppercase;color:var(--dim)}
.wsb-live{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--dim);padding:5px 10px;border-radius:999px;
  border:1px solid var(--line);background:var(--panel)}
.wsb-live i{width:7px;height:7px;border-radius:50%;background:#4b5163}
.wsb-live.on{color:#a7f3d0;border-color:rgba(52,211,153,.35)}
.wsb-live.on i{background:#34d399;box-shadow:0 0 0 0 rgba(52,211,153,.7);animation:wsbPing 1.4s infinite}
.wsb-k{font:600 10px/1 'JetBrains Mono',ui-monospace,monospace;letter-spacing:.12em;text-transform:uppercase;
  color:#a5b4fc;background:rgba(129,140,248,.14);padding:5px 7px;border-radius:6px;flex:none}
.wsb-task{display:flex;gap:10px;align-items:center;background:rgba(0,0,0,.25);border:1px solid var(--line);
  border-radius:12px;padding:10px 12px;font-size:14px;margin-bottom:18px;min-width:0}
.wsb-task-text{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.wsb-sup,.wsb-gate{display:flex;gap:12px;align-items:center;background:var(--panel);border:1px solid var(--line);
  border-radius:16px;padding:12px 16px;margin:0 auto;max-width:460px;transition:all .35s ease}
.wsb-node-icon{width:40px;height:40px;flex:none;border-radius:12px;display:grid;place-items:center;font-size:20px;
  background:linear-gradient(135deg,rgba(129,140,248,.25),rgba(56,189,248,.12));border:1px solid rgba(129,140,248,.3)}
.wsb-node-body{min-width:0}
.wsb-sup-name{font-weight:600;font-size:14px;letter-spacing:-.01em}
.wsb-dim{color:var(--dim);font-weight:400;font-size:12px;margin-left:4px}
.wsb-sup-state,.wsb-gate-state{font-size:13px;color:var(--dim);margin-top:1px}
.wsb-reason{font-size:12px;color:var(--dim);margin-top:3px;max-width:540px;line-height:1.4}
.wsb-sup.st-routing{border-color:rgba(129,140,248,.7);animation:wsbPulse 1.4s infinite}
.wsb-sup.st-routing .wsb-sup-state{color:#c7d2fe}
.wsb-sup.st-assigned{border-color:rgba(129,140,248,.45);box-shadow:0 0 30px -12px #818cf8}
.wsb-wires{width:100%;height:54px;display:block;overflow:visible}
.wsb-flow{stroke-dasharray:5 7;animation:wsbDash .5s linear infinite;filter:drop-shadow(0 0 4px rgba(129,140,248,.8))}
.wsb-agents{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.wsb-card{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:14px;
  transition:all .35s ease;overflow:hidden}
.wsb-card::before{content:"";position:absolute;inset:0;opacity:0;transition:opacity .35s;pointer-events:none;
  background:radial-gradient(240px 120px at 50% -20%,color-mix(in srgb,var(--c) 30%,transparent),transparent 70%)}
.wsb-card.is-active{border-color:color-mix(in srgb,var(--c) 55%,transparent);
  box-shadow:0 0 0 1px color-mix(in srgb,var(--c) 25%,transparent),0 20px 40px -20px var(--c)}
.wsb-card.is-active::before{opacity:1}
.wsb-card:not(.is-active){opacity:.62}
.wsb-card-top{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px;position:relative}
.wsb-avatar{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;font-size:22px;position:relative;
  background:color-mix(in srgb,var(--c) 16%,transparent);border:1px solid color-mix(in srgb,var(--c) 40%,transparent)}
.wsb-card.st-thinking .wsb-avatar::after,.wsb-card.st-tool .wsb-avatar::after{content:"";position:absolute;inset:-5px;
  border-radius:17px;padding:2px;background:conic-gradient(from 0deg,transparent 0 55%,var(--c));
  -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;
  mask-composite:exclude;animation:wsbSpin 1s linear infinite}
.wsb-card.st-waiting .wsb-avatar{border-color:#f59e0b;animation:wsbAmber 1.2s infinite}
.wsb-name{font-weight:600;font-size:15px;letter-spacing:-.01em;position:relative}
.wsb-pill{display:inline-flex;align-items:center;gap:6px;padding:4px 9px;border-radius:999px;font-size:11px;
  font-weight:500;background:rgba(255,255,255,.06);color:var(--dim);white-space:nowrap}
.wsb-pill i{width:6px;height:6px;border-radius:50%;background:currentColor;opacity:.8}
.st-thinking .wsb-pill,.st-tool .wsb-pill{background:color-mix(in srgb,var(--c) 18%,transparent);color:var(--c)}
.st-thinking .wsb-pill i,.st-tool .wsb-pill i{animation:wsbBlink 1s infinite}
.st-waiting .wsb-pill{background:rgba(245,158,11,.16);color:#fbbf24}
.st-done .wsb-pill{background:rgba(52,211,153,.14);color:#34d399}
.st-error .wsb-pill{background:rgba(248,113,113,.14);color:#f87171}
.wsb-detail{font-size:12.5px;color:var(--dim);min-height:34px;margin-top:3px;line-height:1.4;position:relative}
.wsb-chips{display:flex;flex-wrap:wrap;gap:4px;min-height:22px;margin:8px 0;position:relative}
.wsb-chip{font:500 10.5px 'JetBrains Mono',ui-monospace,monospace;padding:3px 7px;border-radius:6px;
  background:rgba(52,211,153,.1);color:#6ee7b7;border:1px solid rgba(52,211,153,.2)}
.wsb-chip.bad{background:rgba(248,113,113,.1);color:#fca5a5;border-color:rgba(248,113,113,.25)}
.wsb-count{font-size:11.5px;color:var(--dim);position:relative;padding-top:8px;border-top:1px solid var(--line)}
.wsb-count b{color:var(--txt);font-weight:600}
.wsb-bottom{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.5fr);gap:12px;margin-top:12px}
.wsb-gate{max-width:none;margin:0;align-items:flex-start}
.wsb-gate .wsb-node-icon{background:linear-gradient(135deg,rgba(245,158,11,.22),rgba(251,191,36,.08));
  border-color:rgba(245,158,11,.3)}
.wsb-gate.g-waiting{border-color:#f59e0b;animation:wsbAmber 1.2s infinite;background:rgba(245,158,11,.07)}
.wsb-gate.g-waiting .wsb-gate-state{color:#fbbf24;font-weight:600}
.wsb-gate.g-approved{border-color:rgba(52,211,153,.5)}.wsb-gate.g-approved .wsb-gate-state{color:#34d399;font-weight:600}
.wsb-gate.g-rejected{border-color:rgba(248,113,113,.5)}.wsb-gate.g-rejected .wsb-gate-state{color:#f87171;font-weight:600}
.wsb-mcp{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:12px 14px}
.wsb-tools{display:flex;flex-wrap:wrap;gap:5px;margin-top:10px}
.wsb-tool{font:500 10.5px 'JetBrains Mono',ui-monospace,monospace;padding:4px 8px;border-radius:7px;
  background:rgba(255,255,255,.03);border:1px solid var(--line);color:var(--dim);transition:all .3s ease}
.wsb-tool em{font-style:normal;margin-right:4px;font-size:9px}
.wsb-tool.hot{color:#0b0d14;background:#a5b4fc;border-color:#c7d2fe;box-shadow:0 0 18px -2px #818cf8;
  transform:translateY(-1px)}
.wsb-tool.hot.gated{background:#fbbf24;border-color:#fde68a;box-shadow:0 0 18px -2px #f59e0b}
.wsb-log{color:#e6e8ef;font-family:Inter,system-ui,sans-serif;background:linear-gradient(180deg,rgba(255,255,255,.04),
  rgba(255,255,255,.015));border:1px solid rgba(255,255,255,.08);border-radius:20px;padding:16px 18px}
.wsb-log-head{display:flex;justify-content:space-between;align-items:center;font:600 13px Inter,sans-serif;
  letter-spacing:.14em;text-transform:uppercase;color:#8b90a3;margin-bottom:10px}
.wsb-log-head .wsb-dim{letter-spacing:0;text-transform:none}
.wsb-timeline{position:relative;max-height:250px;overflow:auto;padding-left:2px}
.wsb-row{position:relative;display:grid;grid-template-columns:28px 1fr auto;gap:10px;align-items:start;
  padding:6px 0;font-size:13px;line-height:1.45}
.wsb-row:not(:last-child)::after{content:"";position:absolute;left:13px;top:32px;bottom:-6px;width:1px;
  background:rgba(255,255,255,.08)}
.wsb-row:first-child{animation:wsbIn .45s ease}
.wsb-dot{width:28px;height:28px;border-radius:9px;display:grid;place-items:center;font-size:13px;
  background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.08)}
.wsb-row:first-child .wsb-dot{border-color:rgba(129,140,248,.5);box-shadow:0 0 14px -4px #818cf8}
.wsb-text{padding-top:4px;word-break:break-word;color:#d5d8e2}
.wsb-t{color:#5d6275;font:11px 'JetBrains Mono',ui-monospace,monospace;padding-top:6px}
.wsb-empty{color:#8b90a3;padding:6px 2px;font-size:13px}
/* media rules must come before the keyframes (see _scope) */
@media (max-width:760px){.wsb-agents,.wsb-bottom{grid-template-columns:1fr}.wsb-wires{display:none}
  .wsb-agents{gap:8px;margin-top:12px}.wsb{padding:14px}.wsb-detail{min-height:0}.wsb-count{display:none}
  .wsb-chips{min-height:0;margin:4px 0 0}.wsb-card{padding:12px}.wsb-card-top{margin-bottom:6px}
  .wsb-avatar{width:38px;height:38px;font-size:18px;border-radius:11px}}
@keyframes wsbSpin{to{transform:rotate(360deg)}}
@keyframes wsbDash{to{stroke-dashoffset:-12}}
@keyframes wsbBlink{50%{opacity:.25}}
@keyframes wsbPing{0%{box-shadow:0 0 0 0 rgba(52,211,153,.7)}100%{box-shadow:0 0 0 8px rgba(52,211,153,0)}}
@keyframes wsbPulse{0%{box-shadow:0 0 0 0 rgba(129,140,248,.55)}100%{box-shadow:0 0 0 14px rgba(129,140,248,0)}}
@keyframes wsbAmber{0%{box-shadow:0 0 0 0 rgba(245,158,11,.5)}100%{box-shadow:0 0 0 14px rgba(245,158,11,0)}}
@keyframes wsbIn{from{opacity:0;transform:translateY(-6px)}to{opacity:1;transform:none}}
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
