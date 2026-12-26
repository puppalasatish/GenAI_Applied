"""Choose a provider from environment variables.

GENAI_PROVIDER=mock (default) | openai | azure | ollama
"""

from __future__ import annotations

import os

from genai_kit.providers.base import LLMProvider, ProviderError
from genai_kit.providers.mock import ScriptedProvider

PROVIDER_KINDS = ("mock", "openai", "azure", "ollama")


def get_provider(
    offline: LLMProvider | None = None,
    env: dict[str, str] | None = None,
) -> LLMProvider:
    """Return the configured provider.

    `offline` is the project's scripted provider, used when GENAI_PROVIDER is
    unset or "mock". This keeps every demo runnable without network access.
    """
    env = dict(os.environ if env is None else env)
    kind = env.get("GENAI_PROVIDER", "mock").strip().lower() or "mock"
    if kind not in PROVIDER_KINDS:
        raise ProviderError(f"GENAI_PROVIDER must be one of {PROVIDER_KINDS}, got {kind!r}")
    if kind == "mock":
        return offline or ScriptedProvider(default="(offline mock reply)")
    from genai_kit.providers.openai_compat import OpenAICompatibleProvider

    return OpenAICompatibleProvider.from_settings(kind, env)
