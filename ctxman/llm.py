"""Thin wrapper around the Anthropic SDK, plus an offline `MockClient`.

Real calls go through the ``anthropic`` package, imported lazily so that this
module (and the whole test suite) imports with zero third-party dependencies.
Every demo path can run fully offline via `MockClient`, which is why ``--mock``
needs no API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Protocol

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .messages import Message

DEFAULT_MODEL = "claude-sonnet-5"


def get_model() -> str:
    """The model id to use, from ``ANTHROPIC_MODEL`` or the default."""
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)


class MissingAPIKeyError(RuntimeError):
    """Raised when a real client is requested but no API key is configured."""


# --------------------------------------------------------------------------- #
# Mock response objects (mirror the shape the Anthropic SDK returns)
# --------------------------------------------------------------------------- #
@dataclass
class _TextBlock:
    text: str
    type: str = "text"


@dataclass
class _Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class MockResponse:
    content: list[_TextBlock]
    model: str
    stop_reason: str = "end_turn"
    usage: _Usage = field(default_factory=_Usage)

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if b.type == "text")


def _response_text(response: object) -> str:
    """Extract concatenated text from a mock or real Anthropic response."""
    parts: list[str] = []
    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)


# --------------------------------------------------------------------------- #
# Mock client
# --------------------------------------------------------------------------- #
def _default_responder(system: str | None, messages: list[dict], max_tokens: int) -> str:
    """Deterministic canned reply that echoes a short slice of the input."""
    joined = " ".join(str(m.get("content", "")) for m in messages)
    words = joined.split()
    head = " ".join(words[:12])
    return f"[mock] {head}" if head else "[mock] (no content)"


class _MockMessages:
    def __init__(self, responder: Callable[[str | None, list[dict], int], str]) -> None:
        self._responder = responder

    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: list[dict],
        system: str | None = None,
        **_: object,
    ) -> MockResponse:
        text = self._responder(system, messages, max_tokens)
        return MockResponse(
            content=[_TextBlock(text=text)],
            model=model,
            usage=_Usage(input_tokens=0, output_tokens=max(1, len(text) // 4)),
        )


class MockClient:
    """Offline stand-in for ``anthropic.Anthropic`` — deterministic, no network."""

    def __init__(
        self, responder: Callable[[str | None, list[dict], int], str] | None = None
    ) -> None:
        self.messages = _MockMessages(responder or _default_responder)


def get_client(*, mock: bool = False, responder: Callable | None = None) -> object:
    """Return a client. ``mock=True`` never touches the network or an API key."""
    if mock:
        return MockClient(responder=responder)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise MissingAPIKeyError(
            "ANTHROPIC_API_KEY is not set. Export it to make real calls, or pass "
            "mock=True (CLI: --mock) to run entirely offline with the built-in MockClient."
        )
    import anthropic  # lazy: only needed for real calls

    return anthropic.Anthropic()


# --------------------------------------------------------------------------- #
# Summarizers (used by CompactSummarize)
# --------------------------------------------------------------------------- #
class Summarizer(Protocol):
    """Anything that can turn a span of messages into a short summary string."""

    def __call__(self, messages: list["Message"]) -> str:
        ...


class LLMSummarizer:
    """Summarize a span of messages with a single model call.

    Works with a real client or `MockClient`, so compaction demos run offline.
    """

    def __init__(self, client: object, model: str | None = None, max_tokens: int = 256) -> None:
        self.client = client
        self.model = model or get_model()
        self.max_tokens = max_tokens

    def __call__(self, messages: list["Message"]) -> str:
        excerpt = "\n".join(f"{m.role}: {m.content}" for m in messages)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=(
                "You compress conversation history. Reply with a single concise "
                "paragraph preserving key facts, decisions, names, and open questions."
            ),
            messages=[{"role": "user", "content": excerpt}],
        )
        return _response_text(response)
