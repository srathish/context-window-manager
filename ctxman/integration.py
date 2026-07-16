"""Glue the manager onto a real (or mock) ``messages.create`` call.

`generate` applies the manager first, converts the fitted conversation into the
Anthropic Messages API shape, and makes the call. Because it accepts any client
exposing ``messages.create``, it works with `MockClient` unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import _response_text, get_client, get_model
from .manager import ContextManager, ManagerReport
from .messages import Conversation


@dataclass
class GenerationResult:
    """Everything a caller might want back from a managed generation."""

    text: str
    response: object
    report: ManagerReport
    fitted: Conversation


def to_api_payload(conversation: Conversation) -> tuple[str | None, list[dict]]:
    """Convert a `Conversation` into ``(system, messages)`` for the API.

    System-role messages (including compaction summaries) are concatenated into
    the ``system`` field in order; the remaining turns become message dicts.
    Tool turns are surfaced as user content so the payload stays valid — see the
    README's Limitations for the caveat here.
    """
    system_parts: list[str] = []
    api_messages: list[dict] = []
    for message in conversation.messages:
        if message.role == "system":
            system_parts.append(message.content)
        else:
            role = "assistant" if message.role == "assistant" else "user"
            api_messages.append({"role": role, "content": message.content})
    system = "\n\n".join(system_parts) if system_parts else None
    return system, api_messages


def generate(
    conversation: Conversation,
    *,
    manager: ContextManager,
    client: object | None = None,
    mock: bool = False,
    model: str | None = None,
    max_tokens: int = 1024,
    **create_kwargs: object,
) -> GenerationResult:
    """Fit ``conversation`` with ``manager``, then call the model once."""
    client = client or get_client(mock=mock)
    fitted, report = manager.fit(conversation)
    system, api_messages = to_api_payload(fitted)

    kwargs: dict = dict(
        model=model or get_model(),
        max_tokens=max_tokens,
        messages=api_messages,
        **create_kwargs,
    )
    if system is not None:
        kwargs["system"] = system

    response = client.messages.create(**kwargs)
    return GenerationResult(
        text=_response_text(response), response=response, report=report, fitted=fitted
    )
