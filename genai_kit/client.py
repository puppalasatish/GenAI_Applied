"""LLMClient: one place that adds retries, tracing and cost accounting to a provider."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

from genai_kit.accounting import CostTracker, count_message_tokens, estimate_tokens
from genai_kit.providers.base import LLMProvider, TransientLLMError
from genai_kit.retry import call_with_retry
from genai_kit.tracing import Tracer, get_logger
from genai_kit.types import Completion, Message, Usage

log = get_logger("client")


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        tracer: Tracer | None = None,
        cost: CostTracker | None = None,
        retries: int = 2,
        base_delay: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        retry_on: tuple[type[BaseException], ...] = (
            TransientLLMError,
            TimeoutError,
            ConnectionError,
        ),
    ) -> None:
        self.provider = provider
        self.tracer = tracer or Tracer()
        self.cost = cost or CostTracker()
        self.retries = retries
        self.base_delay = base_delay
        self.sleep = sleep
        self.retry_on = retry_on

    @property
    def model(self) -> str:
        return self.provider.model

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
        label: str = "llm.chat",
    ) -> Completion:
        with self.tracer.span(label, model=self.provider.model, messages=len(messages)) as span:
            completion = call_with_retry(
                self.provider.complete,
                messages,
                tools=tools,
                temperature=temperature,
                json_mode=json_mode,
                retries=self.retries,
                retry_on=self.retry_on,
                base_delay=self.base_delay,
                sleep=self.sleep,
                on_retry=lambda n, exc, d: log.warning("retry %d after %s (%.2fs)", n, exc, d),
            )
            span.set(
                prompt_tokens=completion.usage.prompt_tokens,
                completion_tokens=completion.usage.completion_tokens,
                tool_calls=len(completion.tool_calls),
            )
            self.cost.add(completion.model, completion.usage, label)
            return completion

    def ask(self, prompt: str, *, system: str | None = None, **kwargs: Any) -> str:
        messages = [Message.system(system)] if system else []
        messages.append(Message.user(prompt))
        return self.chat(messages, **kwargs).text

    def stream(
        self, messages: list[Message], label: str = "llm.stream", **kwargs: Any
    ) -> Iterator[str]:
        with self.tracer.span(label, model=self.provider.model) as span:
            pieces: list[str] = []
            for piece in self.provider.stream(messages, **kwargs):
                pieces.append(piece)
                yield piece
            usage = Usage(count_message_tokens(messages), estimate_tokens("".join(pieces)))
            span.set(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens)
            self.cost.add(self.provider.model, usage, label)
