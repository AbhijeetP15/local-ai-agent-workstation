"""Deterministic stand-ins for the LLM and the embedding model, so tests run offline."""

from __future__ import annotations

import hashlib
import math
import re

from chromadb import Documents, EmbeddingFunction, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class ScriptedChatModel(BaseChatModel):
    """Returns pre-scripted routes and messages in order, and records what it was asked."""

    routes: list = []
    responses: list = []
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        message = self.responses.pop(0)
        if isinstance(message, str):
            message = AIMessage(message)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def pick(_):
            if not self.routes:
                raise RuntimeError("no scripted route")
            item = self.routes.pop(0)
            return schema(route=item, reason="scripted") if isinstance(item, str) else item

        return RunnableLambda(pick)


def tool_call(name: str, args: dict, call_id: str | None = None) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id or f"call_{name}"}])


class HashEmbedding(EmbeddingFunction):
    """Bag-of-words hashing embedding: crude, but deterministic and good enough for tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * self.dim
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @staticmethod
    def name() -> str:
        return "hash-test"

    def get_config(self):
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config):
        return HashEmbedding(config["dim"])
