"""End-to-end manager behaviour: fitting, compaction, termination."""

from __future__ import annotations

import unittest

from ctxman.integration import generate, to_api_payload
from ctxman.llm import MockClient
from ctxman.manager import BudgetError, ContextManager
from ctxman.messages import Conversation, Message
from ctxman.tokens import HeuristicCounter


def _mock_summarizer(messages: list[Message]) -> str:
    return "summary of prior turns"


def _long_conversation(turns: int = 20) -> Conversation:
    conv = Conversation()
    conv.add(Message(role="system", content="pinned system prompt", pinned=True))
    conv.add(Message(role="user", content="PINNED constraint", pinned=True))
    for i in range(turns):
        conv.add(Message(role="user", content=f"user {i} " + "word " * 25))
        conv.add(Message(role="assistant", content=f"assistant {i} " + "word " * 25))
    return conv


class TestManagerFit(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = HeuristicCounter()

    def test_pipeline_fits_and_keeps_pins(self) -> None:
        conv = _long_conversation()
        manager = ContextManager(
            model_context_limit=1200,
            reserved_output_tokens=300,
            counter=self.counter,
            summarizer=_mock_summarizer,
        )
        fitted, report = manager.fit(conv)
        self.assertTrue(report.fits)
        self.assertLessEqual(fitted.total_tokens(self.counter), manager.input_budget)
        pins = {m.content for m in fitted.messages if m.pinned}
        self.assertEqual(pins, {"pinned system prompt", "PINNED constraint"})

    def test_compaction_runs_when_summarizer_present(self) -> None:
        conv = _long_conversation()
        manager = ContextManager(
            model_context_limit=1200,
            reserved_output_tokens=300,
            counter=self.counter,
            summarizer=_mock_summarizer,
        )
        _, report = manager.fit(conv)
        self.assertGreater(report.compacted, 0)

    def test_impossible_budget_raises_clear_error(self) -> None:
        conv = Conversation()
        conv.add(Message(role="system", content="pinned " + "word " * 100, pinned=True))
        manager = ContextManager(
            model_context_limit=20,
            reserved_output_tokens=0,
            counter=self.counter,
            summarizer=_mock_summarizer,
        )
        with self.assertRaises(BudgetError) as ctx:
            manager.fit(conv)
        self.assertIn("irreducible", str(ctx.exception))

    def test_terminates_even_with_tiny_budget(self) -> None:
        # Nothing pinned: an impossibly small budget must terminate (by dropping
        # everything), not loop forever. With no irreducible content it fits.
        conv = _long_conversation()
        for m in conv.messages:
            m.pinned = False
        manager = ContextManager(
            model_context_limit=3,
            reserved_output_tokens=0,
            counter=self.counter,
            summarizer=_mock_summarizer,
        )
        fitted, report = manager.fit(conv)
        self.assertTrue(report.fits)
        self.assertLessEqual(fitted.total_tokens(self.counter), 3)


class TestIntegration(unittest.TestCase):
    def test_generate_with_mock_client(self) -> None:
        conv = _long_conversation()
        manager = ContextManager(
            model_context_limit=1200,
            reserved_output_tokens=300,
            summarizer=_mock_summarizer,
        )
        result = generate(conv, manager=manager, client=MockClient(), max_tokens=128)
        self.assertTrue(result.text.startswith("[mock]"))
        self.assertTrue(result.report.fits)

    def test_to_api_payload_splits_system(self) -> None:
        conv = Conversation()
        conv.add(Message(role="system", content="sys"))
        conv.add(Message(role="user", content="hi"))
        conv.add(Message(role="assistant", content="hello"))
        system, messages = to_api_payload(conv)
        self.assertEqual(system, "sys")
        self.assertEqual(messages, [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])


if __name__ == "__main__":
    unittest.main()
