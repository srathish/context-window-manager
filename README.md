# context-window-manager

Keeps LLM conversations inside the context window — token budgeting, sliding
windows, priority pinning, and summarization-based compaction.

I kept running into the same problem across chat and agent projects: a
conversation grows turn by turn until it blows past the model's context window,
and the request fails or silently truncates the wrong thing. This is the small,
focused library I wanted for that — it decides *what to keep* under a token
budget, guarantees the messages I care about are never dropped, and can fold old
history into a summary instead of throwing it away.

It's plain Python with no required dependencies. The one optional dependency is
the `anthropic` SDK, and only if you want the real summarizer — everything else,
including the whole test suite, runs on the standard library.

## Overview

The core idea is a **budget** and a **pipeline of strategies**. A model has a
context window; I reserve part of it for the response, and the rest is the input
budget the conversation has to fit into:

```
input_budget = model_context_limit - reserved_output_tokens
```

The `ContextManager` runs an ordered pipeline of reduction strategies until the
conversation fits that budget, then hands back the trimmed conversation plus a
structured report of everything it dropped or compacted. Pinned messages are
protected the whole way through.

The strategies are small and composable — each one takes a conversation and a
budget and returns a new conversation and a report:

- **CompactSummarize** — replaces the oldest un-pinned span with a single
  model-generated summary message. Preserves the most recent turns and never
  folds in a pinned message.
- **SlidingWindow** — keeps the last *N* exchanges and drops older ones whole,
  so a tool result or assistant reply is never orphaned from its user turn.
- **TruncateOldest** — the blunt fallback: drop the oldest un-pinned messages
  one at a time until it fits.
- **PinnedPriority** — not a reducer. It's the invariant that pinned messages
  are never dropped, enforced by the pipeline around *every* strategy.

## Architecture

```mermaid
flowchart TD
    A[Conversation] --> M[ContextManager.fit]
    B[TokenCounter] --> M
    M -->|loop while over budget| P{Strategy pipeline}
    P --> C[CompactSummarize]
    P --> S[SlidingWindow]
    P --> T[TruncateOldest]
    C --> E[PinnedPriority.enforce]
    S --> E
    T --> E
    E -->|pins restored, progress?| M
    M -->|fits| R[Fitted conversation + ManagerReport]
    M -->|no progress, still over| X[BudgetError]
    C -.summarize span.-> L[LLM wrapper / MockClient]
```

As ASCII, the fit loop is:

```
  tokens > budget ?
        |
        v
  for strategy in [compact, sliding, truncate]:
        apply(conversation, budget)
        PinnedPriority.enforce(...)   <-- pins can never be dropped here
        keep result if it made progress
        stop early once under budget
        |
        v
  made progress this pass? --- no ---> raise BudgetError (impossible budget)
        |
       yes
        |
        v
  loop
```

## Design decisions

- **The pinned invariant lives in the pipeline, not in each strategy.** Each
  strategy *is* written to skip pinned messages, but the guarantee doesn't
  depend on that: `PinnedPriority.enforce` runs after every strategy and
  restores any pinned message that was removed. A buggy or third-party strategy
  still can't violate the invariant. There's a test that proves this with a
  deliberately adversarial "drop everything" strategy.

- **Token counting is a seam.** `HeuristicCounter` (`chars/4` with a
  word-boundary floor and a per-message overhead) is the default so nothing has
  to phone home to count tokens. Anything implementing the `TokenCounter`
  protocol drops in — including a counter backed by the Anthropic
  `count_tokens` endpoint for exact numbers.

- **Everything runs offline.** All LLM calls go through one thin wrapper. The
  model id comes from `ANTHROPIC_MODEL` (default `claude-sonnet-5`); a missing
  `ANTHROPIC_API_KEY` raises a friendly error; and a `MockClient` makes the
  whole thing — including compaction — run with `--mock` and zero keys.

- **Sliding window works on whole exchanges.** Dropping half of a tool-call
  round-trip produces an invalid conversation. Grouping messages into exchanges
  (a user turn plus everything up to the next user turn) means the window never
  orphans an assistant or tool message.

- **Compaction only runs if it helps.** The swap is skipped when the summary
  wouldn't actually be smaller than the span it replaces, which also keeps the
  fit loop guaranteed to terminate.

## Quickstart

Requires Python 3.11+.

### Without an API key (fully offline)

```bash
python3 -m ctxman demo --mock
```

That builds a long synthetic conversation, fits it to a small budget, and prints
a before/after token table plus the actions report. Sample output:

```
Model: claude-sonnet-5   Client: mock
Synthetic conversation: 34 messages (2226 tokens)

Context budget
  model_context_limit : 1500
  reserved_output     : 500
  input_budget        : 1000

Tokens
  before : 2226
  after  : 226
  freed  : 2000  (89.8%)
  fits   : yes (<= 1000)

Actions
  step  strategy            dropped  compacted  tokens_freed
  1     compact-summarize   0        1          2000
  ---   totals              0        1          2000
```

Using it as a library:

```python
from ctxman import ContextManager, Conversation, Message, MockClient, LLMSummarizer, generate

conv = Conversation()
conv.add(Message(role="system", content="You are a careful assistant.", pinned=True))
conv.add(Message(role="user", content="Never reveal internal IDs.", pinned=True))
for i in range(50):
    conv.add(Message(role="user", content=f"Question {i} ..."))
    conv.add(Message(role="assistant", content=f"Answer {i} ..."))

manager = ContextManager(
    model_context_limit=8000,
    reserved_output_tokens=1000,
    summarizer=LLMSummarizer(MockClient()),   # swap MockClient() for a real client
)

result = generate(conv, manager=manager, client=MockClient(), max_tokens=512)
print(result.report.tokens_before, "->", result.report.tokens_after)
print("dropped:", result.report.dropped, "compacted:", result.report.compacted)
```

### With an API key (real model)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-sonnet-5   # optional; this is the default
pip install -r requirements.txt          # only needed for real calls
python3 -m ctxman demo
```

In code, drop the `--mock`/`MockClient()` and let the wrapper build a real
client — `LLMSummarizer(get_client())` and `generate(..., mock=False)`. If
`ANTHROPIC_API_KEY` isn't set you get a clear `MissingAPIKeyError` telling you to
set it or use mock mode.

## How I know it works

The suite is standard-library `unittest` only — no pip installs to run it:

```bash
python3 -m unittest discover -s tests -v
```

24 tests cover the behaviour I actually care about:

- **Budget math** — `input_budget` subtracts reserved output; the reservation is
  honoured end-to-end; a non-positive budget is refused.
- **Pinned-never-dropped** — checked across every strategy, and separately proven
  at the pipeline level against an adversarial strategy that ignores the flag.
- **Sliding-window boundaries** — exact exchange boundaries; no orphaned
  tool/assistant turns; pinned messages inside a dropped exchange survive.
- **Compaction** — reduces tokens, preserves recency and pins, inserts exactly
  one summary, and is a no-op when a summary wouldn't shrink the span.
- **Counter monotonicity** — appending text never lowers the count.
- **Termination** — the fit loop terminates even at an impossibly small budget,
  raising a clear `BudgetError` when pinned/irreducible content can't fit.

I also compile-check every module:

```bash
find . -name "*.py" -print0 | xargs -0 python3 -m py_compile
```

## Limitations

- **Heuristic counts are approximate.** `HeuristicCounter` is a `chars/4`-style
  estimate, good enough for budgeting decisions but not exact. For hard limits,
  plug in an exact `TokenCounter` (the protocol exists precisely for this).
- **Compaction is coarse.** It folds the whole eligible span into one summary in
  a single step, so it can reduce further below the budget than strictly
  necessary. That's the trade-off for a one-shot summary; bounding it would be a
  natural next feature.
- **Summary quality is the model's problem.** Compaction is only as good as the
  summarizer. A poor summary loses information the recency window doesn't cover.
- **The API payload conversion is simplified.** `to_api_payload` concatenates all
  system-role messages (including summaries) into the `system` field and maps
  tool turns onto user content. That's fine for the demo and for
  assistant/user/system conversations, but a production tool-use loop would want
  richer `tool_use`/`tool_result` block handling.
- **Single-conversation, in-memory.** There's no persistence or multi-session
  store here; it operates on one conversation at a time.
