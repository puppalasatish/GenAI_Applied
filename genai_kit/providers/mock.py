"""Deterministic offline provider.

`ScriptedProvider` replays a fixed script of replies and/or delegates to a
handler function that plays the role of the model. Projects ship a handler
("the scripted brain") so every demo and test runs offline with stable output.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from genai_kit.accounting import count_message_tokens, estimate_tokens
from genai_kit.providers.base import LLMProvider
from genai_kit.types import Completion, Message, Usage

Handler = Callable[[list[Message], list[dict[str, Any]] | None], "str | Completion"]


class ScriptExhausted(RuntimeError):
    pass


class ScriptedProvider(LLMProvider):
    name = "mock"

    def __init__(
        self,
        script: list[Any] | None = None,
        *,
        handler: Handler | None = None,
        default: str | None = None,
        model: str = "scripted-1",
        supports_vision: bool = False,
    ) -> None:
        self.script = list(script or [])
        self.handler = handler
        self.default = default
        self.model = model
        self.supports_vision = supports_vision
        self.calls: list[list[Message]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> Completion:
        self.calls.append(list(messages))
        if self.script:
            reply: Any = self.script.pop(0)
        elif self.handler is not None:
            reply = self.handler
        elif self.default is not None:
            reply = self.default
        else:
            raise ScriptExhausted("scripted provider has no reply left")

        if isinstance(reply, BaseException):
            raise reply
        if callable(reply) and not isinstance(reply, (str, Completion)):
            reply = reply(messages, tools)
        completion = (
            Completion(text=reply) if isinstance(reply, str) else dataclasses.replace(reply)
        )
        if completion.usage.total_tokens == 0:
            completion.usage = Usage(
                count_message_tokens(messages), estimate_tokens(completion.text)
            )
        completion.model = self.model
        if completion.tool_calls:
            completion.finish_reason = "tool_calls"
        return completion


def last_user_text(messages: list[Message]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    return ""


def system_text(messages: list[Message]) -> str:
    return "\n".join(m.content for m in messages if m.role == "system")
