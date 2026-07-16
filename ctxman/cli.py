"""Command-line demo: build a long conversation, fit it, print the report."""

from __future__ import annotations

import argparse

from .integration import generate
from .llm import LLMSummarizer, MissingAPIKeyError, get_client, get_model
from .manager import BudgetError, ContextManager, ManagerReport
from .messages import Conversation, Message
from .tokens import HeuristicCounter, TokenCounter

_LOREM = (
    "We walked through the retrieval design, the trade-offs between chunk size and "
    "recall, and how the caching layer should key on the normalized query so that "
    "repeated questions stay cheap without stale answers."
)


def build_synthetic_conversation(turns: int = 16) -> Conversation:
    """A pinned system prompt, a pinned constraint, and many verbose exchanges."""
    conversation = Conversation()
    conversation.add(
        Message(
            role="system",
            content=(
                "You are a senior engineering assistant. Answer precisely, cite files "
                "and line numbers when relevant, and prefer simple solutions."
            ),
            pinned=True,
        )
    )
    conversation.add(
        Message(
            role="user",
            content="IMPORTANT CONSTRAINT: the service must stay under 200ms p99. Keep this in mind.",
            pinned=True,
        )
    )
    for i in range(turns):
        conversation.add(
            Message(role="user", content=f"Turn {i}: How should we handle case {i}? {_LOREM}")
        )
        conversation.add(
            Message(
                role="assistant",
                content=f"For case {i}, here is the plan and the reasoning behind it. {_LOREM}",
            )
        )
    return conversation


def _render_budget(manager: ContextManager) -> str:
    return (
        "Context budget\n"
        f"  model_context_limit : {manager.model_context_limit}\n"
        f"  reserved_output     : {manager.reserved_output_tokens}\n"
        f"  input_budget        : {manager.input_budget}"
    )


def _render_tokens(report: ManagerReport) -> str:
    before, after = report.tokens_before, report.tokens_after
    pct = (report.tokens_freed / before * 100.0) if before else 0.0
    return (
        "\nTokens\n"
        f"  before : {before}\n"
        f"  after  : {after}\n"
        f"  freed  : {report.tokens_freed}  ({pct:.1f}%)\n"
        f"  fits   : {'yes' if report.fits else 'no'} (<= {report.budget})"
    )


def _render_actions(report: ManagerReport) -> str:
    lines = ["\nActions", "  step  strategy            dropped  compacted  tokens_freed"]
    if not report.steps:
        lines.append("  (conversation already fit the budget)")
    for i, step in enumerate(report.steps, start=1):
        lines.append(
            f"  {i:<4}  {step.strategy:<18}  {step.dropped:<7}  "
            f"{step.compacted:<9}  {step.tokens_freed}"
        )
    lines.append(
        f"  ---   {'totals':<18}  {report.dropped:<7}  {report.compacted:<9}  {report.tokens_freed}"
    )
    return "\n".join(lines)


def cmd_demo(args: argparse.Namespace) -> int:
    counter: TokenCounter = HeuristicCounter()
    conversation = build_synthetic_conversation(args.turns)

    try:
        client = get_client(mock=args.mock)
    except MissingAPIKeyError as exc:
        print(str(exc))
        return 1

    manager = ContextManager(
        model_context_limit=args.context_limit,
        reserved_output_tokens=args.reserved,
        counter=counter,
        summarizer=LLMSummarizer(client),
    )

    print(f"Model: {get_model()}   Client: {'mock' if args.mock else 'anthropic'}")
    print(f"Synthetic conversation: {len(conversation)} messages "
          f"({conversation.total_tokens(counter)} tokens)\n")
    print(_render_budget(manager))

    try:
        result = generate(
            conversation,
            manager=manager,
            client=client,
            model=get_model(),
            max_tokens=args.max_tokens,
        )
    except BudgetError as exc:
        print(f"\nBudgetError: {exc}")
        return 1

    print(_render_tokens(result.report))
    print(_render_actions(result.report))
    print(f"\nFitted conversation: {len(result.fitted)} messages")
    print(f"Model reply: {result.text}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ctxman", description="Context window manager demo.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Build a long conversation and fit it to a budget.")
    demo.add_argument("--mock", action="store_true", help="Run offline with no API key.")
    demo.add_argument("--turns", type=int, default=16, help="Number of user/assistant exchanges.")
    demo.add_argument("--context-limit", type=int, default=1500, dest="context_limit")
    demo.add_argument("--reserved", type=int, default=500, help="Reserved output tokens.")
    demo.add_argument("--max-tokens", type=int, default=300, dest="max_tokens")
    demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)
