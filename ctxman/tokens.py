"""Token counting abstractions.

Everything in the manager is priced in tokens, but the *how* of counting is
deliberately pluggable. `TokenCounter` is the seam: the default
`HeuristicCounter` needs no network and no tokenizer download, while an exact
counter (the Anthropic ``count_tokens`` endpoint, or a local tokenizer) can be
dropped in without touching any other module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .messages import Message

# Every message carries a small fixed cost beyond its text: the role marker and
# the delimiters the model wraps around each turn. Four tokens is the usual
# rule-of-thumb for chat formats and keeps short messages from counting as zero.
PER_MESSAGE_OVERHEAD = 4


@runtime_checkable
class TokenCounter(Protocol):
    """Interface every counter implements.

    To plug an exact counter, implement these two methods. For example, a
    counter backed by the Anthropic API would call
    ``client.messages.count_tokens(...)`` inside ``count_text`` and cache the
    result; the rest of the package is written only against this protocol and
    never assumes the heuristic.
    """

    def count_text(self, text: str) -> int:
        ...

    def count_message(self, message: "Message") -> int:
        ...


class HeuristicCounter:
    """Cheap, dependency-free token estimate.

    The estimate is ``max(chars / 4, word_count)`` rounded to the nearest
    integer, plus a per-message overhead. The ``chars / 4`` term is the common
    approximation for English text; the word-count term is a floor that stops
    whitespace-heavy or very short text from being undercounted. Taking the max
    of two length-monotonic terms keeps the count monotonic: appending text can
    never lower it.
    """

    def __init__(self, per_message_overhead: int = PER_MESSAGE_OVERHEAD) -> None:
        self.per_message_overhead = per_message_overhead

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        char_estimate = len(text) / 4.0
        word_estimate = float(len(text.split()))
        return max(1, round(max(char_estimate, word_estimate)))

    def count_message(self, message: "Message") -> int:
        return self.count_text(message.content) + self.per_message_overhead
