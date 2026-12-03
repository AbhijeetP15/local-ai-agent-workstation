"""Create a fresh sandbox workspace: documents, notes, a sample inbox and a sample calendar.

The inbox and calendar are generated relative to today so the demo always has upcoming events.
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_workspace"


def _weekdays_from(start: date, count: int) -> list[date]:
    days, day = [], start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def sample_calendar(today: date) -> list[dict]:
    def at(day: date, hm: str) -> str:
        return f"{day.isoformat()}T{hm}"

    week = _weekdays_from(today, 6)
    events = [
        {"id": f"standup{i}", "title": "Team standup", "start": at(d, "09:30"), "end": at(d, "09:45"),
         "attendees": ["team@northwind.example"], "description": "Daily sync"}
        for i, d in enumerate(week)
    ]  # fmt: skip
    events += [
        {"id": "e1", "title": "1:1 with Priya (manager)", "start": at(week[0], "11:00"), "end": at(week[0], "11:30"),
         "attendees": ["priya@northwind.example"], "description": "Weekly 1:1"},
        {"id": "e2", "title": "Lunch with Sam", "start": at(week[0], "12:30"), "end": at(week[0], "13:30"),
         "attendees": ["sam.lee@example.com"], "description": ""},
        {"id": "e3", "title": "Focus block: portfolio project", "start": at(week[1], "13:00"),
         "end": at(week[1], "16:00"), "attendees": [], "description": "Deep work"},
        {"id": "e4", "title": "Contoso AI recruiter screen", "start": at(week[2], "15:00"),
         "end": at(week[2], "15:30"), "attendees": ["maria.garcia@contoso.example"],
         "description": "Phone screen for the ML Engineer role"},
        {"id": "e5", "title": "Dentist", "start": at(week[3], "08:00"), "end": at(week[3], "09:00"),
         "attendees": [], "description": ""},
        {"id": "e6", "title": "Sprint planning", "start": at(week[4], "10:00"), "end": at(week[4], "11:30"),
         "attendees": ["team@northwind.example"], "description": ""},
    ]  # fmt: skip
    return sorted(events, key=lambda e: e["start"])


def sample_inbox(today: date) -> list[dict]:
    def ago(days: int, hm: str) -> str:
        return f"{(today - timedelta(days=days)).isoformat()}T{hm}"

    week = _weekdays_from(today, 6)
    return [
        {"id": "m1", "from": "Maria Garcia <maria.garcia@contoso.example>", "date": ago(0, "08:12"),
         "subject": "Next steps: ML Engineer role at Contoso AI",
         "body": "Hi Jordan,\n\nThanks for applying to the Machine Learning Engineer, LLM Applications role. "
                 f"I'd love to set up a 30-minute technical interview with our team next week. Could you send me "
                 f"two or three times that work for you? Our team is free most afternoons.\n\n"
                 f"Also confirming our recruiter screen on {week[2].strftime('%A %b %d')} at 15:00.\n\n"
                 "Best,\nMaria Garcia\nTechnical Recruiter, Contoso AI"},
        {"id": "m2", "from": "Priya Shah <priya@northwind.example>", "date": ago(1, "17:40"),
         "subject": "Q4 planning doc - feedback by Friday?",
         "body": "Hey Jordan, could you review the Q4 planning doc and send feedback by Friday? "
                 "Mainly interested in your take on the data pipeline milestones. Thanks! - Priya"},
        {"id": "m3", "from": "Sam Lee <sam.lee@example.com>", "date": ago(1, "12:05"),
         "subject": "Lunch this week?",
         "body": "Still on for lunch? If that day doesn't work I'm also free later in the week. - Sam"},
        {"id": "m4", "from": "AI Weekly <newsletter@aiweekly.example>", "date": ago(2, "06:00"),
         "subject": "AI Weekly: agents, MCP and evals",
         "body": "This week: why tool-calling evals matter, the Model Context Protocol ecosystem, and "
                 "LangGraph patterns for human-in-the-loop agents."},
        {"id": "m5", "from": "GitHub <noreply@github.example>", "date": ago(3, "22:13"),
         "subject": "[local-ai-agent-workstation] CI passed on main",
         "body": "All checks have passed for the latest commit on main."},
    ]  # fmt: skip


def seed_workspace(dest: Path, reset: bool = False, today: date | None = None) -> Path:
    dest = Path(dest)
    if dest.exists() and reset:
        shutil.rmtree(dest)
    if dest.exists() and any(dest.iterdir()):
        return dest
    today = today or datetime.now().date()
    shutil.copytree(SAMPLE_DIR, dest, dirs_exist_ok=True)
    (dest / "mail").mkdir(exist_ok=True)
    (dest / "mail" / "inbox.json").write_text(json.dumps(sample_inbox(today), indent=2), encoding="utf-8")
    (dest / "calendar").mkdir(exist_ok=True)
    (dest / "calendar" / "events.json").write_text(json.dumps(sample_calendar(today), indent=2), encoding="utf-8")
    return dest
