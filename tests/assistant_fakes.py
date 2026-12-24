"""A fake Anthropic client for the assistant tests: no network, no key."""
from __future__ import annotations

import json
from types import SimpleNamespace


def reply(answer: str, cited=(), refused: bool = False, short: str = "") -> str:
    return json.dumps({"answer": answer, "short_answer": short, "cited_facts": list(cited), "refused": refused})


class FakeClient:
    """`replies` is a list of reply strings (used in order, the last one
    repeats) or a function (system, user) -> reply string."""

    def __init__(self, replies, stop_reason: str = "end_turn"):
        self.replies = replies
        self.stop_reason = stop_reason
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        user = kw["messages"][0]["content"]
        if callable(self.replies):
            text = self.replies(kw["system"], user)
        else:
            text = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100))
