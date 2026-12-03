"""Calendar tools.

* ``SandboxCalendar`` – events stored as JSON in the workspace (public demo, tests, evals).
* ``GoogleCalendar``  – your real primary Google Calendar via the free Calendar API.

Times are ISO strings without offsets (``2026-12-04T14:00``) in the configured time zone.
Creating, moving and deleting events goes through the approval gate.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Protocol


class CalendarError(ValueError):
    pass


def parse_dt(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", ""))
    except ValueError as exc:
        raise CalendarError(f"Use ISO format like 2026-12-04T14:00, got '{value}'") from exc
    return parsed.replace(tzinfo=None, second=0, microsecond=0)


def parse_day(value: str) -> date:
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError as exc:
        raise CalendarError(f"Use a date like 2026-12-04, got '{value}'") from exc


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M")


class CalendarBackend(Protocol):
    def list_events(self, start: date, end: date) -> list[dict]: ...

    def create(self, title: str, start: datetime, end: datetime, attendees: list[str], description: str) -> dict: ...

    def update(self, event_id: str, changes: dict) -> dict: ...

    def delete(self, event_id: str) -> str: ...


def find_free_slots(
    backend: CalendarBackend, day: date, duration_minutes: int = 30, day_start: int = 9, day_end: int = 17
) -> list[dict]:
    """Gaps of at least ``duration_minutes`` between events within working hours."""
    if not 5 <= duration_minutes <= 480:
        raise CalendarError("duration_minutes must be between 5 and 480")
    cursor = datetime.combine(day, time(day_start))
    end_of_day = datetime.combine(day, time(day_end))
    busy = sorted((parse_dt(e["start"]), parse_dt(e["end"])) for e in backend.list_events(day, day))
    slots = []
    for start, end in [*busy, (end_of_day, end_of_day)]:
        if (min(start, end_of_day) - cursor) >= timedelta(minutes=duration_minutes):
            slots.append({"start": _fmt(cursor), "end": _fmt(min(start, end_of_day))})
        cursor = max(cursor, end)
    return slots


def _validate(title: str, start: datetime, end: datetime) -> None:
    if not title.strip():
        raise CalendarError("Event title is required")
    if end <= start:
        raise CalendarError("Event end must be after its start")
    if end - start > timedelta(hours=12):
        raise CalendarError("Events longer than 12 hours are not supported")


class SandboxCalendar:
    def __init__(self, root: Path):
        self.file = Path(root) / "calendar" / "events.json"

    def _load(self) -> list[dict]:
        return json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else []

    def _save(self, events: list[dict]) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(sorted(events, key=lambda e: e["start"]), indent=2), encoding="utf-8")

    def list_events(self, start: date, end: date) -> list[dict]:
        lo, hi = datetime.combine(start, time.min), datetime.combine(end, time.max)
        return [e for e in self._load() if parse_dt(e["start"]) <= hi and parse_dt(e["end"]) >= lo]

    def create(self, title, start, end, attendees, description) -> dict:
        _validate(title, start, end)
        event = {
            "id": f"e{uuid.uuid4().hex[:6]}",
            "title": title.strip(),
            "start": _fmt(start),
            "end": _fmt(end),
            "attendees": attendees,
            "description": description,
        }
        self._save([*self._load(), event])
        return event

    def update(self, event_id: str, changes: dict) -> dict:
        events = self._load()
        for event in events:
            if event["id"] == event_id:
                event.update({k: v for k, v in changes.items() if v not in (None, "")})
                _validate(event["title"], parse_dt(event["start"]), parse_dt(event["end"]))
                self._save(events)
                return event
        raise CalendarError(f"No event with id {event_id}")

    def delete(self, event_id: str) -> str:
        events = self._load()
        kept = [e for e in events if e["id"] != event_id]
        if len(kept) == len(events):
            raise CalendarError(f"No event with id {event_id}")
        self._save(kept)
        return f"Deleted event {event_id}"


class GoogleCalendar:
    """Real primary Google Calendar. Needs `workstation google-login` once (see README)."""

    def __init__(self, credentials, timezone: str):
        from googleapiclient.discovery import build

        self.api = build("calendar", "v3", credentials=credentials, cache_discovery=False).events()
        self.tz = timezone

    def _to_google(self, dt: datetime) -> dict:
        return {"dateTime": dt.isoformat(), "timeZone": self.tz}

    def _from_google(self, e: dict) -> dict:
        start = e["start"].get("dateTime") or e["start"].get("date") + "T00:00"
        end = e["end"].get("dateTime") or e["end"].get("date") + "T00:00"
        return {
            "id": e["id"],
            "title": e.get("summary", "(no title)"),
            "start": _fmt(datetime.fromisoformat(start).replace(tzinfo=None)),
            "end": _fmt(datetime.fromisoformat(end).replace(tzinfo=None)),
            "attendees": [a["email"] for a in e.get("attendees", [])],
            "description": e.get("description", ""),
        }

    def list_events(self, start: date, end: date) -> list[dict]:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(self.tz)
        res = self.api.list(
            calendarId="primary",
            timeMin=datetime.combine(start, time.min, tz).isoformat(),
            timeMax=datetime.combine(end, time.max, tz).isoformat(),
            singleEvents=True,
            orderBy="startTime",
            timeZone=self.tz,
            maxResults=100,
        ).execute()
        return [self._from_google(e) for e in res.get("items", [])]

    def create(self, title, start, end, attendees, description) -> dict:
        _validate(title, start, end)
        body = {"summary": title, "start": self._to_google(start), "end": self._to_google(end)}
        if attendees:
            body["attendees"] = [{"email": a} for a in attendees]
        if description:
            body["description"] = description
        return self._from_google(self.api.insert(calendarId="primary", body=body).execute())

    def update(self, event_id: str, changes: dict) -> dict:
        body = {}
        if changes.get("title"):
            body["summary"] = changes["title"]
        if changes.get("start"):
            body["start"] = self._to_google(parse_dt(changes["start"]))
        if changes.get("end"):
            body["end"] = self._to_google(parse_dt(changes["end"]))
        if changes.get("description"):
            body["description"] = changes["description"]
        return self._from_google(self.api.patch(calendarId="primary", eventId=event_id, body=body).execute())

    def delete(self, event_id: str) -> str:
        self.api.delete(calendarId="primary", eventId=event_id).execute()
        return f"Deleted event {event_id}"
