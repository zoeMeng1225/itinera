"""A fake Anthropic client and content-block builders, shared by the tests. No API calls."""

import copy
from typing import Any

from anthropic.types import (
    ContentBlock,
    Message,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
)

MODEL = "claude-haiku-5-5"


def text_block(text: str) -> TextBlock:
    return TextBlock(type="text", text=text)


def thinking_block(signature: str = "sig_test_123") -> ThinkingBlock:
    # Haiku 5.5 omits thinking text by default: an empty string plus a signature.
    return ThinkingBlock(type="thinking", thinking="", signature=signature)


def tool_use(id: str, name: str, input: dict[str, object]) -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id=id, name=name, input=input)


def make_message(
    content: list[ContentBlock],
    stop_reason: StopReason = "end_turn",
    *,
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> Message:
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model=MODEL,
        content=content,
        stop_reason=stop_reason,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def text_message(text: str, stop_reason: StopReason = "end_turn") -> Message:
    return make_message([text_block(text)] if text else [], stop_reason)


class FakeMessages:
    """Stands in for client.messages: returns queued replies and records each call."""

    def __init__(self, replies: list[Message]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Message:
        # Deep copy, so a messages list the caller appends to later doesn't change this record.
        self.calls.append(copy.deepcopy(kwargs))
        if not self._replies:
            raise AssertionError("More API calls were made than the test expected")
        return self._replies.pop(0)


class FakeClient:
    def __init__(self, replies: list[Message]) -> None:
        self.messages = FakeMessages(replies)
