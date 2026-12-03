"""Web research tools: search and page reading.

* ``LiveWeb``    – DuckDuckGo search (free, no API key) and an HTTP page reader.
* ``FixtureWeb`` – a recorded set of pages, so tests and evals are reproducible offline.

The page reader refuses private/loopback addresses so a public deployment can't be used to
probe its own network (SSRF).
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

USER_AGENT = "Mozilla/5.0 (compatible; LocalAIAgentWorkstation/1.0; research agent)"


class WebError(RuntimeError):
    pass


class WebBackend(Protocol):
    def search(self, query: str, max_results: int = 5) -> list[dict]: ...

    def fetch(self, url: str, max_chars: int = 6000) -> dict: ...


def check_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise WebError("Only http(s) URLs can be fetched")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise WebError(f"Could not resolve {parsed.hostname}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise WebError("Refusing to fetch a private or local network address")


def html_to_text(html: str, max_chars: int = 6000) -> tuple[str, str]:
    """Return ``(title, readable_text)`` from an HTML page."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks = [el.get_text(" ", strip=True) for el in root.find_all(["h1", "h2", "h3", "p", "li", "td", "pre"])]
    text = "\n".join(b for b in blocks if len(b) > 2) or root.get_text(" ", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return title, text[:max_chars]


class LiveWeb:
    def search(self, query: str, max_results: int = 5) -> list[dict]:
        from ddgs import DDGS

        try:
            raw = DDGS().text(query, max_results=max_results)
        except Exception as exc:  # noqa: BLE001 - network/rate-limit errors become tool errors
            raise WebError(f"Search failed: {exc}") from exc
        return [
            {"title": r.get("title", ""), "url": r.get("href") or r.get("url", ""), "snippet": r.get("body", "")}
            for r in raw[:max_results]
        ]

    def fetch(self, url: str, max_chars: int = 6000) -> dict:
        import httpx

        check_public_url(url)
        try:
            resp = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=15, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise WebError(f"Could not fetch {url}: {exc}") from exc
        check_public_url(str(resp.url))  # redirects must stay public too
        if resp.status_code >= 400:
            raise WebError(f"{url} returned HTTP {resp.status_code}")
        content_type = resp.headers.get("content-type", "")
        if "html" in content_type:
            title, text = html_to_text(resp.text, max_chars)
        elif content_type.startswith("text/") or "json" in content_type:
            title, text = "", resp.text[:max_chars]
        else:
            raise WebError(f"Unsupported content type: {content_type or 'unknown'}")
        return {"url": str(resp.url), "title": title, "text": text}


class FixtureWeb:
    """Offline web made of recorded pages: ``[{"url", "title", "text"}]``."""

    def __init__(self, path: Path):
        self.pages = json.loads(Path(path).read_text(encoding="utf-8"))

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        words = set(re.findall(r"[a-z0-9]+", query.lower()))

        def score(page: dict) -> int:
            haystack = set(re.findall(r"[a-z0-9]+", f"{page['title']} {page['text']}".lower()))
            return len(words & haystack)

        ranked = sorted(self.pages, key=score, reverse=True)
        return [
            {"title": p["title"], "url": p["url"], "snippet": p["text"][:200]}
            for p in ranked[:max_results]
            if score(p) > 0
        ]

    def fetch(self, url: str, max_chars: int = 6000) -> dict:
        for page in self.pages:
            if page["url"].rstrip("/") == url.rstrip("/"):
                return {"url": page["url"], "title": page["title"], "text": page["text"][:max_chars]}
        raise WebError(f"Could not fetch {url}: HTTP 404")
