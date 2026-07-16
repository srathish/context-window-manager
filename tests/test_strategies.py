"""Strategy behaviour: pins, sliding-window boundaries, compaction."""

from __future__ import annotations

import unittest

from ctxman.messages import Conversation, Message
from ctxman.strategies import (
    Action,
    ActionsReport,
    CompactSummarize,
    PinnedPriority,
    SlidingWindow,
    TruncateOldest,
    group_exchanges,
)
from ctxman.tokens import HeuristicCounter


def _mock_summarizer(messages: list[Message]) -> str:
    return "summary"


class TestPinnedInvariant(unittest.TestCase):
    """Pinned messages survive every strategy (enforced by the pipeline)."""

    def _conversation(self) -> Conversation:
        conv = Conversation()
        conv.add(Message(role="system", content="pinned system prompt", pinned=True))
        for i in range(6):
            conv.add(Message(role="user", content=f"user {i} " + "word " * 20))
            conv.add(Message(role="assistant", content=f"assistant {i} " + "word " * 20))
        conv.add(Message(role="user", content="PINNED CONSTRAINT stays", pinned=True))
        return conv

    def _pinned_contents(self, conv: Conversation) -> set[str]:
        return {m.content for m in conv.messages if m.pinned}

    def test_each_strategy_keeps_pins(self) -> None:
        pinner = PinnedPriority()
        strategies = [
            TruncateOldest(),
            SlidingWindow(keep_exchanges=1),
            CompactSummarize(_mock_summarizer, keep_recent=1, min_span=2),
        ]
        for strategy in strategies:
            conv = self._conversation()
            expected = self._pinned_contents(conv)
            result, report = strategy.apply(conv, budget=5)
            result, report = pinner.enforce(conv, result, report)
            self.assertEqual(
                self._pinned_contents(result), expected, f"{strategy.name} dropped a pin"
            )

    def test_pipeline_restores_pins_from_adversarial_strategy(self) -> None:
        """A strategy that ignores pins must still not violate the invariant."""

        class DropEverything:
            name = "drop-everything"

            def apply(self, conversation, budget):
                report = ActionsReport(self.name)
                for m in conversation.messages:
                    report.actions.append(Action("drop", m.role, 1, pinned=m.pinned))
                return Conversation([]), report

        conv = self._conversation()
        expected = self._pinned_contents(conv)
        result, report = DropEverything().apply(conv, budget=1)
        result, report = PinnedPriority().enforce(conv, result, report)
        self.assertEqual(self._pinned_contents(result), expected)
        # Every surviving message is a pin; no pinned drop-action leaked through.
        self.assertTrue(all(m.pinned for m in result.messages))
        self.assertFalse(any(a.pinned for a in report.actions))


class TestSlidingWindow(unittest.TestCase):
    def test_exchange_boundaries_never_orphan(self) -> None:
        conv = Conversation()
        conv.add(Message(role="system", content="preamble"))
        for i in range(4):
            conv.add(Message(role="user", content=f"u{i}"))
            conv.add(Message(role="assistant", content=f"a{i}"))
            conv.add(Message(role="tool", content=f"t{i}"))

        result, report = SlidingWindow(keep_exchanges=2).apply(conv, budget=0)
        contents = [(m.role, m.content) for m in result.messages]
        # Preamble kept; whole exchanges 2 and 3 kept intact; 0 and 1 dropped.
        self.assertEqual(
            contents,
            [
                ("system", "preamble"),
                ("user", "u2"), ("assistant", "a2"), ("tool", "t2"),
                ("user", "u3"), ("assistant", "a3"), ("tool", "t3"),
            ],
        )
        # No assistant/tool message survives without its user turn.
        seen_user = False
        for role, _ in contents:
            if role == "user":
                seen_user = True
            elif role in ("assistant", "tool"):
                self.assertTrue(seen_user, "orphaned assistant/tool message")

    def test_pinned_message_in_dropped_exchange_is_kept(self) -> None:
        conv = Conversation()
        for i in range(4):
            pinned = i == 0
            conv.add(Message(role="user", content=f"u{i}", pinned=pinned))
            conv.add(Message(role="assistant", content=f"a{i}"))
        result, _ = SlidingWindow(keep_exchanges=1).apply(conv, budget=0)
        contents = [m.content for m in result.messages]
        self.assertIn("u0", contents)  # pinned, though its exchange was dropped

    def test_grouping_attaches_tools_to_user(self) -> None:
        messages = [
            Message(role="system", content="s"),
            Message(role="user", content="u1"),
            Message(role="assistant", content="a1"),
            Message(role="tool", content="t1"),
            Message(role="user", content="u2"),
        ]
        groups = group_exchanges(messages)
        self.assertEqual(len(groups), 3)  # preamble, exchange 1, exchange 2
        self.assertEqual([m.content for m in groups[1]], ["u1", "a1", "t1"])


class TestCompactSummarize(unittest.TestCase):
    def _conversation(self) -> Conversation:
        conv = Conversation()
        conv.add(Message(role="system", content="pinned prompt", pinned=True))
        for i in range(2):
            conv.add(Message(role="user", content=f"old u{i} " + "word " * 25))
            conv.add(Message(role="assistant", content=f"old a{i} " + "word " * 25))
        conv.add(Message(role="user", content="recent user turn stays"))
        conv.add(Message(role="assistant", content="recent assistant turn stays"))
        return conv

    def test_reduces_tokens_and_inserts_summary(self) -> None:
        counter = HeuristicCounter()
        conv = self._conversation()
        before = conv.total_tokens(counter)
        result, report = CompactSummarize(_mock_summarizer, keep_recent=2).apply(conv, budget=0)
        self.assertLess(result.total_tokens(counter), before)
        self.assertEqual(report.compacted, 1)
        summaries = [m for m in result.messages if m.metadata.get("compaction")]
        self.assertEqual(len(summaries), 1)
        self.assertGreaterEqual(summaries[0].metadata["summarized"], 2)

    def test_preserves_recency_and_pins(self) -> None:
        conv = self._conversation()
        result, _ = CompactSummarize(_mock_summarizer, keep_recent=2).apply(conv, budget=0)
        contents = [m.content for m in result.messages]
        self.assertIn("pinned prompt", contents)  # pin preserved
        self.assertEqual(contents[-2:], ["recent user turn stays", "recent assistant turn stays"])

    def test_noop_when_summary_would_not_shrink(self) -> None:
        # A giant summary means compaction would not help — leave things alone.
        conv = self._conversation()
        big = lambda messages: "x " * 500  # noqa: E731 - inline for the test
        result, report = CompactSummarize(big, keep_recent=2).apply(conv, budget=0)
        self.assertEqual(len(result), len(conv))
        self.assertEqual(report.compacted, 0)


if __name__ == "__main__":
    unittest.main()
