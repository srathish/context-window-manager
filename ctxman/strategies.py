"""Composable reduction strategies and the pinned-priority invariant.

Every reducing strategy implements a single interface::

    apply(conversation, budget) -> (Conversation, ActionsReport)

Strategies are pure: they return a new `Conversation` and never mutate the input
or its messages. The pinned invariant is *not* the responsibility of any single
strategy — it is enforced centrally by `PinnedPriority.enforce`, which the
`ContextManager` applies around every strategy in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .llm import Summarizer
from .messages import Conversation, Message
from .tokens import HeuristicCounter, TokenCounter


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
@dataclass
class Action:
    """One thing a strategy did to the conversation."""

    kind: str  # "drop" or "compact"
    role: str
    tokens_freed: int
    summarized: int = 0  # for "compact": how many messages were folded in
    pinned: bool = False  # True only if a strategy targeted a pinned message


@dataclass
class ActionsReport:
    """Structured record of what a single strategy did."""

    strategy: str
    actions: list[Action] = field(default_factory=list)

    @property
    def dropped(self) -> int:
        return sum(1 for a in self.actions if a.kind == "drop")

    @property
    def compacted(self) -> int:
        return sum(1 for a in self.actions if a.kind == "compact")

    @property
    def tokens_freed(self) -> int:
        return sum(a.tokens_freed for a in self.actions)

    def __bool__(self) -> bool:
        return bool(self.actions)


@runtime_checkable
class Strategy(Protocol):
    """The one interface every reducing strategy implements."""

    name: str

    def apply(self, conversation: Conversation, budget: int) -> tuple[Conversation, ActionsReport]:
        ...


# --------------------------------------------------------------------------- #
# Exchange grouping (shared by the sliding window)
# --------------------------------------------------------------------------- #
def group_exchanges(messages: list[Message]) -> list[list[Message]]:
    """Group messages into exchanges so tool/assistant turns are never orphaned.

    A new group starts at each ``user`` turn; every following non-user message
    (assistant replies, tool results) attaches to that group. Any messages that
    precede the first user turn form a leading "preamble" group (typically the
    system prompt). Keeping or dropping whole groups guarantees an assistant or
    tool message is never separated from the user turn it belongs to.
    """
    groups: list[list[Message]] = []
    current: list[Message] = []
    for m in messages:
        if m.role == "user" and current:
            groups.append(current)
            current = [m]
        else:
            current.append(m)
    if current:
        groups.append(current)
    return groups


# --------------------------------------------------------------------------- #
# Reducing strategies
# --------------------------------------------------------------------------- #
class TruncateOldest:
    """Drop the oldest unpinned messages until the conversation fits."""

    name = "truncate-oldest"

    def __init__(self, counter: TokenCounter | None = None) -> None:
        self.counter = counter or HeuristicCounter()

    def apply(self, conversation: Conversation, budget: int) -> tuple[Conversation, ActionsReport]:
        counter = self.counter
        remaining = list(conversation.messages)
        report = ActionsReport(self.name)
        total = sum(counter.count_message(m) for m in remaining)
        index = 0
        while total > budget and index < len(remaining):
            message = remaining[index]
            if message.pinned:
                index += 1
                continue
            freed = counter.count_message(message)
            report.actions.append(Action("drop", message.role, freed))
            total -= freed
            del remaining[index]  # next message shifts into this index
        return Conversation(remaining), report


class SlidingWindow:
    """Keep only the last ``keep_exchanges`` exchanges; drop older ones whole.

    Exchanges are dropped in their entirety (see `group_exchanges`), so no tool
    or assistant turn is ever orphaned from its user turn. The leading preamble
    (system prompt) is always kept, and pinned messages inside a dropped
    exchange are left in place.
    """

    name = "sliding-window"

    def __init__(self, keep_exchanges: int = 6, counter: TokenCounter | None = None) -> None:
        self.keep_exchanges = keep_exchanges
        self.counter = counter or HeuristicCounter()

    def apply(self, conversation: Conversation, budget: int) -> tuple[Conversation, ActionsReport]:
        counter = self.counter
        report = ActionsReport(self.name)
        groups = group_exchanges(conversation.messages)
        if not groups:
            return Conversation([]), report

        # Split off a leading preamble (a group that does not start with a user).
        exchanges = groups
        if not groups[0] or groups[0][0].role != "user":
            exchanges = groups[1:]

        if len(exchanges) <= self.keep_exchanges:
            return Conversation(list(conversation.messages)), report

        drop_groups = exchanges[: len(exchanges) - self.keep_exchanges]
        drop_ids: set[int] = set()
        for group in drop_groups:
            for message in group:
                if message.pinned:
                    continue
                drop_ids.add(id(message))
                report.actions.append(Action("drop", message.role, counter.count_message(message)))

        kept = [m for m in conversation.messages if id(m) not in drop_ids]
        return Conversation(kept), report


class CompactSummarize:
    """Replace the oldest unpinned span with a model-generated summary message.

    Recency is preserved (the last ``keep_recent`` messages are never touched),
    pinned messages are never folded in (the span stops at a pin), and the swap
    is skipped when the summary would not actually be smaller than the span it
    replaces. The ``summarizer`` is any callable ``list[Message] -> str`` and is
    fully mockable.
    """

    name = "compact-summarize"

    def __init__(
        self,
        summarizer: Summarizer,
        counter: TokenCounter | None = None,
        keep_recent: int = 2,
        min_span: int = 2,
    ) -> None:
        self.summarizer = summarizer
        self.counter = counter or HeuristicCounter()
        self.keep_recent = keep_recent
        self.min_span = min_span

    def apply(self, conversation: Conversation, budget: int) -> tuple[Conversation, ActionsReport]:
        counter = self.counter
        messages = list(conversation.messages)
        report = ActionsReport(self.name)
        cutoff = max(0, len(messages) - self.keep_recent)

        span_start, span_end = self._oldest_unpinned_span(messages, cutoff)
        if span_start is None or (span_end - span_start) < self.min_span:
            return Conversation(messages), report

        span = messages[span_start:span_end]
        span_tokens = sum(counter.count_message(m) for m in span)
        summary = Message(
            role="system",
            content=f"[Summary of {len(span)} earlier message(s)] " + self.summarizer(span),
            pinned=False,
            metadata={"compaction": True, "summarized": len(span)},
        )
        summary_tokens = counter.count_message(summary)
        if summary_tokens >= span_tokens:
            return Conversation(messages), report  # would not help; leave untouched

        new_messages = messages[:span_start] + [summary] + messages[span_end:]
        report.actions.append(
            Action("compact", "system", span_tokens - summary_tokens, summarized=len(span))
        )
        return Conversation(new_messages), report

    @staticmethod
    def _oldest_unpinned_span(
        messages: list[Message], cutoff: int
    ) -> tuple[int | None, int | None]:
        i = 0
        while i < cutoff:
            if not messages[i].pinned:
                j = i
                while j < cutoff and not messages[j].pinned:
                    j += 1
                return i, j
            i += 1
        return None, None


# --------------------------------------------------------------------------- #
# The pinned invariant (enforced by the pipeline, not by each strategy)
# --------------------------------------------------------------------------- #
class PinnedPriority:
    """The guarantee that pinned messages are never dropped.

    This is deliberately *not* implemented inside each reducing strategy. The
    `ContextManager` calls `enforce` around every strategy, so the invariant
    holds no matter what a strategy does — including a buggy or third-party
    strategy that ignores the ``pinned`` flag. Its own ``apply`` is a no-op, so
    it can still sit in a pipeline as a named, composable component.
    """

    name = "pinned-priority"

    def apply(self, conversation: Conversation, budget: int) -> tuple[Conversation, ActionsReport]:
        return Conversation(list(conversation.messages)), ActionsReport(self.name)

    def enforce(
        self, original: Conversation, result: Conversation, report: ActionsReport
    ) -> tuple[Conversation, ActionsReport]:
        """Restore any pinned message a strategy dropped, keeping original order."""
        result_ids = {id(m) for m in result.messages}
        dropped_pinned = [m for m in original.messages if m.pinned and id(m) not in result_ids]
        if not dropped_pinned:
            return result, report

        original_ids = {id(m) for m in original.messages}
        merged: list[Message] = []
        placed: set[int] = set()
        # Rebuild in original order, keeping every pinned message and every
        # survivor. (Reducing strategies that drop pins do not also insert new
        # messages, so nothing is misplaced in practice.)
        for message in original.messages:
            if message.pinned or id(message) in result_ids:
                merged.append(message)
                placed.add(id(message))
        # Append any brand-new messages the strategy produced (e.g. summaries).
        for message in result.messages:
            if id(message) not in original_ids and id(message) not in placed:
                merged.append(message)
                placed.add(id(message))

        kept_actions = [a for a in report.actions if not a.pinned]
        return Conversation(merged), ActionsReport(report.strategy, kept_actions)
