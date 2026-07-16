"""The `ContextManager`: run a strategy pipeline until the conversation fits.

Budget arithmetic is deliberately explicit: the model has a total context
window, some of which must be *reserved* for the response. The manager only ever
tries to fit the input into ``model_context_limit - reserved_output_tokens``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .messages import Conversation
from .strategies import (
    ActionsReport,
    CompactSummarize,
    PinnedPriority,
    SlidingWindow,
    Strategy,
    TruncateOldest,
)
from .tokens import HeuristicCounter, TokenCounter


class BudgetError(ValueError):
    """Raised when the conversation cannot be made to fit the input budget."""


@dataclass
class ManagerReport:
    """Aggregate record of a `ContextManager.fit` run."""

    budget: int
    tokens_before: int
    tokens_after: int
    steps: list[ActionsReport] = field(default_factory=list)

    @property
    def fits(self) -> bool:
        return self.tokens_after <= self.budget

    @property
    def dropped(self) -> int:
        return sum(s.dropped for s in self.steps)

    @property
    def compacted(self) -> int:
        return sum(s.compacted for s in self.steps)

    @property
    def tokens_freed(self) -> int:
        return self.tokens_before - self.tokens_after


class ContextManager:
    """Fit a conversation into a model's context window.

    Args:
        model_context_limit: Total context window of the target model.
        reserved_output_tokens: Tokens to hold back for the model's reply.
        counter: Token counter (defaults to `HeuristicCounter`).
        strategies: Ordered reduction pipeline. If omitted, a sensible default
            is built; `CompactSummarize` is included only when a ``summarizer``
            is supplied (it needs one to run).
        summarizer: Optional callable used to build the default `CompactSummarize`.
    """

    def __init__(
        self,
        model_context_limit: int,
        reserved_output_tokens: int,
        *,
        counter: TokenCounter | None = None,
        strategies: list[Strategy] | None = None,
        summarizer: object | None = None,
    ) -> None:
        self.model_context_limit = model_context_limit
        self.reserved_output_tokens = reserved_output_tokens
        self.counter = counter or HeuristicCounter()
        self.strategies = strategies if strategies is not None else self._default_strategies(summarizer)
        self.pinned = PinnedPriority()

    def _default_strategies(self, summarizer: object | None) -> list[Strategy]:
        strategies: list[Strategy] = []
        if summarizer is not None:
            # Compaction preserves information, so try it before dropping anything.
            strategies.append(CompactSummarize(summarizer, counter=self.counter))
        strategies.append(SlidingWindow(counter=self.counter))
        strategies.append(TruncateOldest(counter=self.counter))
        return strategies

    @property
    def input_budget(self) -> int:
        """Tokens available for the conversation after reserving for output."""
        return self.model_context_limit - self.reserved_output_tokens

    def fit(self, conversation: Conversation) -> tuple[Conversation, ManagerReport]:
        """Reduce ``conversation`` until it fits the input budget.

        Returns the reduced conversation and a structured report. Raises
        `BudgetError` if the budget is non-positive, or if a full pass over the
        pipeline makes no progress while still over budget (an impossible
        budget, e.g. pinned content alone exceeds it).
        """
        counter = self.counter
        budget = self.input_budget
        tokens_before = conversation.total_tokens(counter)

        if budget <= 0:
            raise BudgetError(
                f"input budget is {budget} (model_context_limit="
                f"{self.model_context_limit} - reserved_output_tokens="
                f"{self.reserved_output_tokens}); reserve fewer output tokens."
            )

        current = conversation.copy()
        steps: list[ActionsReport] = []

        while current.total_tokens(counter) > budget:
            before_pass = current.total_tokens(counter)
            for strategy in self.strategies:
                before = current.total_tokens(counter)
                candidate, report = strategy.apply(current, budget)
                # Pipeline-level invariant: pins survive whatever the strategy did.
                candidate, report = self.pinned.enforce(current, candidate, report)
                if candidate.total_tokens(counter) < before:
                    current = candidate
                    if report:
                        steps.append(report)
                    if current.total_tokens(counter) <= budget:
                        break
            if current.total_tokens(counter) >= before_pass:
                remaining = current.total_tokens(counter)
                raise BudgetError(
                    f"cannot reduce conversation to {budget} tokens; {remaining} tokens "
                    "remain and are pinned or otherwise irreducible."
                )

        return current, ManagerReport(
            budget=budget,
            tokens_before=tokens_before,
            tokens_after=current.total_tokens(counter),
            steps=steps,
        )
