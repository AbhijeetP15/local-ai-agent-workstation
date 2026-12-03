"""Web, email and calendar tools (sandbox backends and the offline web fixture)."""

from datetime import date, datetime

import pytest

from workstation.config import Settings
from workstation.tools import calendar as cal
from workstation.tools import mail, web

MONDAY = date(2026, 12, 7)


# ----- web -------------------------------------------------------------------------
def test_fixture_search_ranks_relevant_page():
    w = web.FixtureWeb(Settings(_env_file=None).web_fixture)
    hits = w.search("when was the Model Context Protocol announced")
    assert hits[0]["url"] == "https://www.anthropic.com/news/model-context-protocol"
    assert "Nov 25, 2024" in w.fetch(hits[0]["url"])["text"]


def test_fixture_unknown_url_is_an_error():
    with pytest.raises(web.WebError):
        web.FixtureWeb(Settings(_env_file=None).web_fixture).fetch("https://nope.example/")


def test_html_to_text_drops_boilerplate():
    html = (
        "<html><head><title>T</title><script>evil()</script></head><body><nav>menu</nav>"
        "<main><h1>Heading</h1><p>Real content here.</p></main><footer>foot</footer></body></html>"
    )
    title, text = web.html_to_text(html)
    assert title == "T" and "Real content here." in text
    assert "evil" not in text and "menu" not in text and "foot" not in text


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/",
        "http://localhost/admin",
        "file:///etc/passwd",
        "http://10.0.0.5/",
        "http://169.254.169.254/latest/meta-data",
    ],
)
def test_page_reader_blocks_private_addresses(url):
    with pytest.raises(web.WebError):
        web.check_public_url(url)


# ----- mail ------------------------------------------------------------------------
def test_sandbox_inbox_search_and_read(workspace):
    box = mail.SandboxMail(workspace)
    hits = box.search("contoso interview")
    assert [h["id"] for h in hits] == ["m1"]
    assert "maria.garcia@contoso.example" in box.read("m1")["from"]
    assert len(box.search()) == 5


def test_sandbox_send_goes_to_outbox_only(workspace):
    box = mail.SandboxMail(workspace)
    result = box.send("maria.garcia@contoso.example", "Interview times", "Tuesday 2pm works.")
    assert "not delivered" in result
    assert box.sent()[0]["to"] == ["maria.garcia@contoso.example"]


@pytest.mark.parametrize("to", ["", "not-an-email", "a@b.com, bad", ",".join(f"u{i}@x.com" for i in range(6))])
def test_invalid_recipients_rejected(workspace, to):
    with pytest.raises(mail.MailError):
        mail.SandboxMail(workspace).send(to, "s", "b")


# ----- calendar --------------------------------------------------------------------
def test_sample_calendar_and_free_slots(workspace):
    c = cal.SandboxCalendar(workspace)
    monday = [e["title"] for e in c.list_events(MONDAY, MONDAY)]
    assert monday == ["Team standup", "1:1 with Priya (manager)", "Lunch with Sam"]
    slots = cal.find_free_slots(c, MONDAY, 60)
    assert slots == [
        {"start": "2026-12-07T09:45", "end": "2026-12-07T11:00"},
        {"start": "2026-12-07T11:30", "end": "2026-12-07T12:30"},
        {"start": "2026-12-07T13:30", "end": "2026-12-07T17:00"},
    ]


def test_create_update_delete_event(workspace):
    c = cal.SandboxCalendar(workspace)
    ev = c.create("Mock interview", datetime(2026, 12, 8, 10), datetime(2026, 12, 8, 10, 30), [], "")
    assert ev["start"] == "2026-12-08T10:00"
    moved = c.update(ev["id"], {"start": "2026-12-08T11:00", "end": "2026-12-08T11:30"})
    assert moved["start"] == "2026-12-08T11:00"
    assert "Deleted" in c.delete(ev["id"])
    with pytest.raises(cal.CalendarError):
        c.delete(ev["id"])


@pytest.mark.parametrize(
    "start,end", [("2026-12-08T10:00", "2026-12-08T09:00"), ("2026-12-08T08:00", "2026-12-09T08:00")]
)
def test_invalid_event_times_rejected(workspace, start, end):
    with pytest.raises(cal.CalendarError):
        cal.SandboxCalendar(workspace).create("x", cal.parse_dt(start), cal.parse_dt(end), [], "")


def test_bad_date_format_is_a_clear_error():
    with pytest.raises(cal.CalendarError, match="ISO"):
        cal.parse_dt("next tuesday at 3")
