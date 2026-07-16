"""Conversation data model: a `Message` and a `Conversation` container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tokens import TokenCounter


@dataclass
class Message:
    """A single turn.

    Attributes:
        role: One of ``"system"``, ``"user"``, ``"assistant"``, ``"tool"``.
        content: The message text.
        pinned: When ``True`` the manager guarantees this message is never
            dropped or compacted, regardless of budget pressure.
        metadata: Free-form dict for provenance (e.g. a compaction marker).
    """

    role: str
    content: str
    pinned: bool = False
    metadata: dict = field(default_factory=dict)


class Conversation:
    """An ordered list of messages.

    Message objects are treated as immutable once added: strategies produce new
    conversations by re-listing existing messages (or inserting new ones) rather
    than mutating fields. That lets the manager track messages by identity when
    it enforces the pinned invariant.
    """

    def __init__(self, messages: list[Message] | None = None) -> None:
        self.messages: list[Message] = list(messages) if messages else []

    def add(self, message: Message) -> "Conversation":
        self.messages.append(message)
        return self

    def extend(self, messages: list[Message]) -> "Conversation":
        self.messages.extend(messages)
        return self

    def copy(self) -> "Conversation":
        """Return a new container over the *same* message objects.

        Only the list is copied, not the messages, so identity is preserved for
        invariant checks while the two conversations can diverge in membership.
        """
        return Conversation(list(self.messages))

    def total_tokens(self, counter: "TokenCounter") -> int:
        return sum(counter.count_message(m) for m in self.messages)

    @property
    def pinned(self) -> list[Message]:
        return [m for m in self.messages if m.pinned]

    def __iter__(self) -> Iterator[Message]:
        return iter(self.messages)

    def __len__(self) -> int:
        return len(self.messages)

    def __getitem__(self, index: int) -> Message:
        return self.messages[index]

    def __repr__(self) -> str:
        return f"Conversation({len(self.messages)} messages)"
