"""The UI's agent board is a pure state machine, so its transitions are unit-tested here."""

from workstation import board as b


def run_turn():
    board = b.start_turn(b.new_board(), "Run the tests <script>")
    assert board["supervisor"] == "routing"
    board = b.apply_step(board, {"node": "supervisor", "events": [{"type": "route", "agent": "dev", "reason": "code"}]})
    assert board["route"] == "dev" and board["agents"]["dev"]["status"] == "thinking"
    board = b.apply_step(board, {"node": "dev", "events": [], "planned": ["run_shell"]})
    assert board["agents"]["dev"]["status"] == "tool" and board["hot_tools"] == ["run_shell"]
    return board


def test_full_turn_with_approval():
    board = b.mark_waiting(run_turn(), [{"tool": "run_shell", "args": {}, "id": "1"}])
    assert board["approval"] == "waiting" and board["agents"]["dev"]["status"] == "waiting"
    board = b.apply_step(
        board, {"node": "approval", "events": [{"type": "approval", "approved": True, "actions": ["run_shell"]}]}
    )
    board = b.apply_step(
        board,
        {
            "node": "tools",
            "events": [
                {"type": "tool_call", "agent": "dev", "tool": "run_shell", "args": {"command": "pytest"}, "ok": True}
            ],
        },
    )
    board = b.apply_step(board, {"node": "dev", "events": [], "planned": []})
    board = b.finish(board)
    assert board["approval"] == "approved"
    assert board["agents"]["dev"]["status"] == "done" and board["agents"]["dev"]["done"] == 1
    assert board["agents"]["dev"]["tools"] == [{"name": "run_shell", "ok": True}]
    assert board["agents"]["docs"]["status"] == "idle"


def test_rejection_sends_agent_back_to_thinking():
    board = b.apply_step(
        run_turn(), {"node": "approval", "events": [{"type": "approval", "approved": False, "actions": ["run_shell"]}]}
    )
    assert board["approval"] == "rejected" and board["agents"]["dev"]["status"] == "thinking"


def test_render_escapes_user_text_and_highlights_active_agent():
    html = b.render_board(run_turn())
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "is-active" in html and "wsb-flow" in html
    assert "<script>" not in b.render_log(run_turn())


def test_new_turn_resets_status_but_keeps_counts():
    board = b.finish(run_turn())
    board = b.start_turn(board, "next")
    assert board["agents"]["dev"]["status"] == "idle" and board["agents"]["dev"]["done"] == 1


def test_css_is_scoped_to_the_board():
    assert ":is(#board,#activity) .wsb-card" in b.BOARD_CSS
