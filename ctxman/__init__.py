"""ctxman: keep LLM conversations inside the context window.

Token budgeting, sliding windows, priority pinning, and summarization-based
compaction, behind a small strategy pipeline.
"""

from __future__ import annotations

from .integration import GenerationResult, generate, to_api_payload
from .llm import (
    DEFAULT_MODEL,
    LLMSummarizer,
    MissingAPIKeyError,
    MockClient,
    Summarizer,
    get_client,
    get_model,
)
from .manager import BudgetError, ContextManager, ManagerReport
from .messages import Conversation, Message
from .strategies import (
    Action,
    ActionsReport,
    CompactSummarize,
    PinnedPriority,
    SlidingWindow,
    Strategy,
    TruncateOldest,
    group_exchanges,
)
from .tokens import PER_MESSAGE_OVERHEAD, HeuristicCounter, TokenCounter

__all__ = [
    "Action",
    "ActionsReport",
    "BudgetError",
    "CompactSummarize",
    "ContextManager",
    "Conversation",
    "DEFAULT_MODEL",
    "GenerationResult",
    "HeuristicCounter",
    "LLMSummarizer",
    "ManagerReport",
    "Message",
    "MissingAPIKeyError",
    "MockClient",
    "PER_MESSAGE_OVERHEAD",
    "PinnedPriority",
    "SlidingWindow",
    "Strategy",
    "Summarizer",
    "TokenCounter",
    "TruncateOldest",
    "generate",
    "get_client",
    "get_model",
    "group_exchanges",
    "to_api_payload",
]
