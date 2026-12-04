"""Runtime configuration, read from environment variables (prefix ``WS_``) or a ``.env`` file."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["ollama", "groq", "gemini"]

# Sensible free defaults for each provider. Override with WS_MODEL.
DEFAULT_MODELS: dict[str, str] = {
    "ollama": "qwen2.5:7b",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-3.5-flash-lite",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WS_", env_file=".env", extra="ignore")

    # --- LLM -----------------------------------------------------------------
    llm_provider: Provider = "ollama"
    model: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    # Client-side throttle so free tiers don't return 429s. 0 = no limit.
    requests_per_minute: float | None = None

    # --- Storage -------------------------------------------------------------
    # Every file and note tool is confined to this directory; the sandbox inbox and calendar live here too.
    workspace_dir: Path = Path("workspace")
    chroma_dir: Path = Path(".chroma")

    # --- Integrations ----------------------------------------------------------
    # web: "live" searches DuckDuckGo (free, no key); "fixture" uses recorded pages (tests, evals).
    web_mode: Literal["live", "fixture"] = "live"
    web_fixture: Path = Path(__file__).resolve().parent.parent / "evals" / "web_fixture.json"
    # google: "sandbox" = sample inbox + calendar in the workspace (public demo);
    #         "live" = your real Gmail + Google Calendar (run `workstation google-login` once).
    google_mode: Literal["sandbox", "live"] = "sandbox"
    google_client_secrets: Path = Path("credentials.json")
    google_token_file: Path = Path("~/.config/local-ai-agent-workstation/google_token.json")
    timezone: str = "UTC"
    # Pin "now" (tests and evals) so relative dates like "tomorrow" are reproducible.
    fixed_now: datetime | None = None

    # --- Safety --------------------------------------------------------------
    # Demo mode (public web demo): the sandbox inbox and calendar are reset on every start.
    # File writes are size-capped and approval is required in every mode.
    demo_mode: bool = False
    max_agent_steps: int = 8
    max_write_bytes: int = 50_000

    def now(self) -> datetime:
        return self.fixed_now or datetime.now()

    @property
    def resolved_rpm(self) -> float:
        if self.requests_per_minute is not None:
            return self.requests_per_minute
        return {"gemini": 12, "groq": 25}.get(self.llm_provider, 0)

    @property
    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS[self.llm_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()
