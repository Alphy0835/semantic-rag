"""LLM provider interface for generation, reranking and the eval judge.

`OfflineLLM` is deterministic and bundled so tests/demo run with no key.
`ClaudeLLM` uses the Anthropic SDK when ANTHROPIC_API_KEY is set. Model ids and
cost reasoning live in references/models.md.
"""
from __future__ import annotations

import os
from typing import Protocol


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OfflineLLM:
    """No network. Returns deterministic, structure-only responses.

    It never invents facts: generation falls back to the extractive path, and
    the judge approximates faithfulness lexically. Good enough to make the
    harness runnable and the numbers reproducible; production swaps in Claude.
    """

    name = "offline"

    def complete(self, system: str, user: str) -> str:
        return ""  # signals callers to use their deterministic fallback


class ClaudeLLM:
    def __init__(self, model: str = "claude-haiku-4-5-20251001", max_tokens: int = 1024) -> None:
        try:
            import anthropic  # noqa: F401
        except ImportError as e:
            raise RuntimeError("pip install anthropic to use ClaudeLLM") from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"claude:{model}"

    def complete(self, system: str, user: str) -> str:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


def get_llm(name: str = "offline", **kw) -> LLM:
    if name == "offline":
        return OfflineLLM()
    if name == "claude":
        return ClaudeLLM(**kw)
    raise ValueError(f"Unknown llm {name!r} (offline|claude)")
