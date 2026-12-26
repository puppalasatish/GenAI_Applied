"""Token estimation and cost accounting.

Token counts are estimated with a simple characters-per-token heuristic so the
kit stays dependency free. Real providers report exact usage, which is used
whenever it is available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from genai_kit.types import Message, Usage

# Illustrative USD prices per one million tokens (input, output).
# Prices change often; override them via CostTracker(prices=...).
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
}

CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about four characters per token for English)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def count_message_tokens(messages: list[Message]) -> int:
    return sum(estimate_tokens(m.content) + MESSAGE_OVERHEAD_TOKENS for m in messages)


class BudgetExceeded(RuntimeError):
    """Raised when a CostTracker crosses its configured budget."""


@dataclass
class UsageRecord:
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    label: str = ""


@dataclass
class CostTracker:
    prices: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_PRICES))
    budget_usd: float | None = None
    max_tokens: int | None = None
    records: list[UsageRecord] = field(default_factory=list)

    def price_for(self, model: str, usage: Usage) -> float:
        price_in, price_out = self.prices.get(model, (0.0, 0.0))
        return (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1_000_000

    def add(self, model: str, usage: Usage, label: str = "") -> float:
        cost = self.price_for(model, usage)
        self.records.append(
            UsageRecord(model, usage.prompt_tokens, usage.completion_tokens, cost, label)
        )
        if self.budget_usd is not None and self.total_cost > self.budget_usd:
            raise BudgetExceeded(
                f"cost ${self.total_cost:.6f} exceeded budget ${self.budget_usd:.6f}"
            )
        if self.max_tokens is not None and self.total_tokens > self.max_tokens:
            raise BudgetExceeded(f"{self.total_tokens} tokens exceeded limit {self.max_tokens}")
        return cost

    @property
    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.prompt_tokens + r.completion_tokens for r in self.records)

    @property
    def calls(self) -> int:
        return len(self.records)

    def summary(self) -> str:
        return (
            f"{self.calls} LLM call(s), {self.total_tokens} tokens, "
            f"estimated cost ${self.total_cost:.6f}"
        )
