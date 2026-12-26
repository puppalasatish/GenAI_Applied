"""genai_kit - the small shared toolkit used by every project in this repository.

provider abstraction  -> genai_kit.providers (ScriptedProvider offline, OpenAI-compatible online)
reliability           -> genai_kit.retry, genai_kit.client.LLMClient
observability         -> genai_kit.tracing, genai_kit.accounting
building blocks       -> genai_kit.tools, genai_kit.structured, genai_kit.retrieval,
                         genai_kit.grounding
"""

from genai_kit.accounting import CostTracker, estimate_tokens
from genai_kit.client import LLMClient
from genai_kit.providers import LLMProvider, ScriptedProvider, get_provider
from genai_kit.tracing import Tracer, get_logger
from genai_kit.types import Attachment, Completion, Message, ToolCall, Usage

__version__ = "0.1.0"

__all__ = [
    "Attachment",
    "Completion",
    "CostTracker",
    "LLMClient",
    "LLMProvider",
    "Message",
    "ScriptedProvider",
    "ToolCall",
    "Tracer",
    "Usage",
    "estimate_tokens",
    "get_logger",
    "get_provider",
]
