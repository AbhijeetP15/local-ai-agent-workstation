"""Email tools.

* ``SandboxMail`` – an inbox and outbox stored as JSON in the workspace. "Sent" mail is
  written to ``mail/outbox/`` and never leaves the machine. Used by the public demo, tests
  and evals.
* ``GmailMail``   – your real Gmail through the free Gmail API (``WS_GOOGLE_MODE=live``).

Sending always goes through the agent graph's approval gate first.
"""

from __future__ import annotations

import base64
import json
import re
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from typing import Protocol

EMAIL_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[A-Za-z]{2,}$")


class MailError(ValueError):
    pass


class MailBackend(Protocol):
    def search(self, query: str = "", max_results: int = 10) -> list[dict]: ...

    def read(self, message_id: str) -> dict: ...

    def send(self, to: str, subject: str, body: str) -> str: ...


def parse_recipients(to: str) -> list[str]:
    recipients = [r.strip() for r in re.split(r"[,;]", to) if r.strip()]
    if not recipients:
        raise MailError("At least one recipient is required")
    if len(recipients) > 5:
        raise MailError("At most 5 recipients per email")
    bad = [r for r in recipients if not EMAIL_RE.match(r)]
    if bad:
        raise MailError(f"Invalid email address: {', '.join(bad)}")
    return recipients


class SandboxMail:
    def __init__(self, root: Path):
        self.dir = Path(root) / "mail"
        self.inbox_file = self.dir / "inbox.json"
        self.outbox = self.dir / "outbox"

    def _inbox(self) -> list[dict]:
        if not self.inbox_file.exists():
            return []
        return json.loads(self.inbox_file.read_text(encoding="utf-8"))

    def search(self, query: str = "", max_results: int = 10) -> list[dict]:
        needle = query.lower().strip()
        hits = []
        for msg in sorted(self._inbox(), key=lambda m: m["date"], reverse=True):
            text = f"{msg['from']} {msg['subject']} {msg['body']}".lower()
            if not needle or all(word in text for word in needle.split()):
                hits.append({k: msg[k] for k in ("id", "from", "subject", "date")} | {"snippet": msg["body"][:120]})
        return hits[:max_results]

    def read(self, message_id: str) -> dict:
        for msg in self._inbox():
            if msg["id"] == message_id:
                return msg
        raise MailError(f"No email with id {message_id}")

    def send(self, to: str, subject: str, body: str) -> str:
        recipients = parse_recipients(to)
        if not subject.strip() or not body.strip():
            raise MailError("Subject and body are required")
        self.outbox.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        record = {"to": recipients, "subject": subject, "body": body, "sent_at": datetime.now().isoformat()}
        (self.outbox / f"{stamp}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return f"Sandbox: email to {', '.join(recipients)} saved to mail/outbox (not delivered)"

    def sent(self) -> list[dict]:
        if not self.outbox.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.outbox.glob("*.json"))]


class GmailMail:
    """Real Gmail. Needs `workstation google-login` once (see README)."""

    def __init__(self, credentials):
        from googleapiclient.discovery import build

        self.api = build("gmail", "v1", credentials=credentials, cache_discovery=False).users()

    @staticmethod
    def _header(msg: dict, name: str) -> str:
        for h in msg.get("payload", {}).get("headers", []):
            if h["name"].lower() == name.lower():
                return h["value"]
        return ""

    def search(self, query: str = "", max_results: int = 10) -> list[dict]:
        listed = self.api.messages().list(userId="me", q=query or "in:inbox", maxResults=max_results).execute()
        out = []
        for ref in listed.get("messages", []):
            msg = (
                self.api.messages()
                .get(userId="me", id=ref["id"], format="metadata", metadataHeaders=["From", "Subject", "Date"])
                .execute()
            )
            out.append({
                "id": msg["id"],
                "from": self._header(msg, "From"),
                "subject": self._header(msg, "Subject"),
                "date": self._header(msg, "Date"),
                "snippet": msg.get("snippet", ""),
            })  # fmt: skip
        return out

    def read(self, message_id: str) -> dict:
        msg = self.api.messages().get(userId="me", id=message_id, format="full").execute()
        return {
            "id": msg["id"],
            "from": self._header(msg, "From"),
            "to": self._header(msg, "To"),
            "subject": self._header(msg, "Subject"),
            "date": self._header(msg, "Date"),
            "body": _plain_text(msg.get("payload", {}))[:8000] or msg.get("snippet", ""),
        }

    def send(self, to: str, subject: str, body: str) -> str:
        recipients = parse_recipients(to)
        mime = MIMEText(body)
        mime["to"], mime["subject"] = ", ".join(recipients), subject
        raw = base64.urlsafe_b64encode(mime.as_bytes()).decode()
        sent = self.api.messages().send(userId="me", body={"raw": raw}).execute()
        return f"Sent to {', '.join(recipients)} (Gmail id {sent['id']})"


def _plain_text(payload: dict) -> str:
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")
    for part in payload.get("parts", []) or []:
        text = _plain_text(part)
        if text:
            return text
    return ""
