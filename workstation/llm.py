"""Provider switch: one function returns a LangChain chat model for the configured backend.

* ``ollama`` – fully local (default). Needs ``ollama serve`` and a pulled model.
* ``gemini`` – free-tier cloud API, used by the public demo. Needs ``GOOGLE_API_KEY``.
* ``groq``   – free-tier cloud API. Needs ``GROQ_API_KEY``.

Imports are lazy so a local install only needs the provider it uses.
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from .config import Settings


class ProviderConfigError(RuntimeError):
    pass


def build_llm(settings: Settings) -> BaseChatModel:
    provider, model, temp = settings.llm_provider, settings.resolved_model, settings.temperature
    limiter = None
    if settings.resolved_rpm > 0:
        # A small burst allowance keeps single questions snappy while staying under the per-minute quota.
        limiter = InMemoryRateLimiter(
            requests_per_second=settings.resolved_rpm / 60, check_every_n_seconds=0.2, max_bucket_size=3
        )
        limiter.available_tokens = 3  # start full instead of empty, so the first request doesn't wait

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=settings.ollama_base_url, temperature=temp)

    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise ProviderConfigError("Set GROQ_API_KEY to use the groq provider (free at console.groq.com)")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temp, max_retries=4, rate_limiter=limiter)

    if provider == "gemini":
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise ProviderConfigError("Set GOOGLE_API_KEY to use the gemini provider (free at aistudio.google.com)")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temp, max_retries=6, rate_limiter=limiter)

    raise ProviderConfigError(f"Unknown provider: {provider}")
