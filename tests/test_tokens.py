"""Token counter behaviour: monotonicity and per-message overhead."""

from __future__ import annotations

import unittest

from ctxman.messages import Message
from ctxman.tokens import PER_MESSAGE_OVERHEAD, HeuristicCounter


class TestHeuristicCounter(unittest.TestCase):
    def setUp(self) -> None:
        self.counter = HeuristicCounter()

    def test_empty_text_is_zero(self) -> None:
        self.assertEqual(self.counter.count_text(""), 0)

    def test_monotonic_as_text_grows(self) -> None:
        # Longer text (built by appending) must never count fewer tokens.
        text = ""
        previous = 0
        for word in ("alpha", " beta", " gamma", " delta words here", " and even more"):
            text += word
            current = self.counter.count_text(text)
            self.assertGreaterEqual(current, previous, f"regressed at {text!r}")
            previous = current

    def test_monotonic_on_whitespace_and_code(self) -> None:
        base = "def f(x):\n    return x * 2\n"
        prev = self.counter.count_text(base)
        for _ in range(50):
            base += "    # another line of commentary that grows the body\n"
            cur = self.counter.count_text(base)
            self.assertGreaterEqual(cur, prev)
            prev = cur

    def test_message_includes_overhead(self) -> None:
        message = Message(role="user", content="hello world this is a message")
        self.assertEqual(
            self.counter.count_message(message),
            self.counter.count_text(message.content) + PER_MESSAGE_OVERHEAD,
        )

    def test_short_message_never_zero(self) -> None:
        self.assertGreaterEqual(self.counter.count_text("a"), 1)


if __name__ == "__main__":
    unittest.main()
