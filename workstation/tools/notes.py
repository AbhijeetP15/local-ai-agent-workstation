"""Markdown notes stored in ``<workspace>/notes``."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

NOTES_DIR = "notes"


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not slug:
        raise ValueError("Note title must contain letters or numbers")
    return slug[:60]


def _notes_dir(root: Path) -> Path:
    path = Path(root) / NOTES_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_notes(root: Path) -> list[dict]:
    notes = []
    for path in sorted(_notes_dir(root).glob("*.md")):
        first = path.read_text(encoding="utf-8").splitlines()[:1]
        title = first[0].lstrip("# ").strip() if first else path.stem
        notes.append({"file": f"{NOTES_DIR}/{path.name}", "title": title})
    return notes


def search_notes(root: Path, query: str) -> list[dict]:
    needle = query.lower()
    results = []
    for path in sorted(_notes_dir(root).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if needle in text.lower():
            results.append({"file": f"{NOTES_DIR}/{path.name}", "excerpt": text[:400]})
    return results


def add_note(root: Path, title: str, body: str) -> str:
    """Create a note, or append to it if a note with the same title exists."""
    path = _notes_dir(root) / f"{_slug(title)}.md"
    stamp = date.today().isoformat()
    if path.exists():
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n\n## {stamp}\n\n{body.strip()}\n")
        return f"Appended to {NOTES_DIR}/{path.name}"
    path.write_text(f"# {title.strip()}\n\n_{stamp}_\n\n{body.strip()}\n", encoding="utf-8")
    return f"Created {NOTES_DIR}/{path.name}"
