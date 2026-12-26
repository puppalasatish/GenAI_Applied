"""Provider interface: every LLM backend implements `complete` (and optionally `stream`)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from genai_kit.types import Completion, Message


class ProviderError(RuntimeError):
    """Non-retryable provider failure (bad request, auth, configuration)."""


class TransientLLMError(RuntimeError):
    """Retryable failure such as a rate limit, timeout or dropped connection."""


class LLMProvider(ABC):
    name: str = "base"
    model: str = "unknown"
    supports_vision: bool = False

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> Completion: ...

    def stream(self, messages: list[Message], **kwargs: Any) -> Iterator[str]:
        """Default streaming: complete, then yield word-sized pieces."""
        text = self.complete(messages, **kwargs).text
        yield from re.findall(r"\S+\s*|\s+", text)
