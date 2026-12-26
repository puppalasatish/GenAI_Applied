"""OpenAI-compatible provider (OpenAI, Azure OpenAI, Ollama's /v1 endpoint).

The `openai` package is imported lazily so the rest of the kit works without it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from genai_kit.providers.base import LLMProvider, ProviderError, TransientLLMError
from genai_kit.types import Completion, Message, ToolCall, Usage


def to_openai_message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    data: dict[str, Any] = {"role": message.role}
    if message.attachments:
        parts: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
        parts += [
            {"type": "image_url", "image_url": {"url": a.to_data_url()}}
            for a in message.attachments
        ]
        data["content"] = parts
    else:
        data["content"] = message.content
    if message.tool_calls:
        data["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in message.tool_calls
        ]
    return data


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"__raw__": raw}
    return value if isinstance(value, dict) else {"value": value}


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, client: Any, model: str, *, name: str = "openai", vision: bool = True):
        self.client = client
        self.model = model
        self.name = name
        self.supports_vision = vision

    @classmethod
    def from_settings(cls, kind: str, env: dict[str, str]) -> OpenAICompatibleProvider:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ProviderError("install the optional extra: pip install -e '.[openai]'") from exc

        if kind == "openai":
            key = env.get("OPENAI_API_KEY")
            if not key:
                raise ProviderError("OPENAI_API_KEY is not set")
            client = openai.OpenAI(api_key=key)
            return cls(client, env.get("OPENAI_MODEL", "gpt-4o-mini"), name="openai")
        if kind == "azure":
            missing = [
                k
                for k in (
                    "AZURE_OPENAI_ENDPOINT",
                    "AZURE_OPENAI_API_KEY",
                    "AZURE_OPENAI_DEPLOYMENT",
                )
                if not env.get(k)
            ]
            if missing:
                raise ProviderError(f"missing Azure settings: {', '.join(missing)}")
            client = openai.AzureOpenAI(
                azure_endpoint=env["AZURE_OPENAI_ENDPOINT"],
                api_key=env["AZURE_OPENAI_API_KEY"],
                api_version=env.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            )
            return cls(client, env["AZURE_OPENAI_DEPLOYMENT"], name="azure")
        if kind == "ollama":
            client = openai.OpenAI(
                base_url=env.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama",
            )
            return cls(client, env.get("OLLAMA_MODEL", "llama3.1"), name="ollama", vision=False)
        raise ProviderError(f"unknown provider kind: {kind}")

    def _request(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        json_mode: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [to_openai_message(m) for m in messages],
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = [{"type": "function", "function": spec} for spec in tools]
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _call(self, **kwargs: Any) -> Any:
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            transient = {"RateLimitError", "APITimeoutError", "APIConnectionError"}
            if type(exc).__name__ in transient:
                raise TransientLLMError(str(exc)) from exc
            raise

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> Completion:
        response = self._call(**self._request(messages, tools, temperature, json_mode))
        choice = response.choices[0]
        msg = choice.message
        tool_calls = [
            ToolCall(tc.id, tc.function.name, _parse_arguments(tc.function.arguments))
            for tc in (getattr(msg, "tool_calls", None) or [])
        ]
        usage = response.usage
        return Completion(
            text=msg.content or "",
            tool_calls=tool_calls,
            usage=Usage(usage.prompt_tokens, usage.completion_tokens) if usage else Usage(),
            model=getattr(response, "model", self.model),
            finish_reason=choice.finish_reason or "stop",
        )

    def stream(self, messages: list[Message], **kwargs: Any) -> Iterator[str]:
        request = self._request(
            messages,
            kwargs.get("tools"),
            kwargs.get("temperature", 0.0),
            kwargs.get("json_mode", False),
        )
        for chunk in self._call(stream=True, **request):
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
