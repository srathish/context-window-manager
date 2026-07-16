"""Budget arithmetic: reserved output is honoured, impossible budgets are refused."""

from __future__ import annotations

import unittest

from ctxman.manager import BudgetError, ContextManager
from ctxman.messages import Conversation, Message
from ctxman.tokens import HeuristicCounter


def _filler(n: int) -> Conversation:
    conv = Conversation()
    for i in range(n):
        conv.add(Message(role="user", content=f"message {i} " + "word " * 30))
    return conv


class TestBudget(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = HeuristicCounter()

    def test_input_budget_subtracts_reserved(self) -> None:
        manager = ContextManager(model_context_limit=1000, reserved_output_tokens=250)
        self.assertEqual(manager.input_budget, 750)

    def test_reserved_output_is_honoured(self) -> None:
        conv = _filler(40)
        limit, reserved = 1000, 400
        manager = ContextManager(model_context_limit=limit, reserved_output_tokens=reserved)
        fitted, report = manager.fit(conv)
        budget = limit - reserved
        self.assertLessEqual(fitted.total_tokens(self.counter), budget)
        self.assertEqual(report.budget, budget)
        # And it actually had to remove something to get there.
        self.assertGreater(report.tokens_before, report.tokens_after)

    def test_non_positive_budget_raises(self) -> None:
        manager = ContextManager(model_context_limit=500, reserved_output_tokens=500)
        with self.assertRaises(BudgetError):
            manager.fit(_filler(5))

    def test_conversation_already_fits_is_unchanged(self) -> None:
        conv = _filler(2)
        manager = ContextManager(model_context_limit=100000, reserved_output_tokens=1000)
        fitted, report = manager.fit(conv)
        self.assertEqual(len(fitted), len(conv))
        self.assertEqual(report.steps, [])
        self.assertTrue(report.fits)

    def test_original_conversation_not_mutated(self) -> None:
        conv = _filler(30)
        original_len = len(conv)
        manager = ContextManager(model_context_limit=800, reserved_output_tokens=300)
        manager.fit(conv)
        self.assertEqual(len(conv), original_len)


if __name__ == "__main__":
    unittest.main()
