"""Pydantic models for support-ticket triage."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator


def _casefold(value: Any) -> Any:
    """Models often return 'Billing' or 'HIGH'; normalise before enum validation."""
    return value.strip().lower() if isinstance(value, str) else value


class Category(StrEnum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    FEEDBACK = "feedback"
    OTHER = "other"


class Priority(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class TicketTriage(BaseModel):
    """Structured view of a free-text support ticket."""

    model_config = ConfigDict(extra="forbid")

    category: Annotated[Category, BeforeValidator(_casefold)]
    priority: Annotated[Priority, BeforeValidator(_casefold)]
    summary: str = Field(min_length=5, max_length=160, description="One-line summary")
    product_area: str | None = Field(default=None, description="e.g. sync, billing, login")
    sentiment: float = Field(ge=-1.0, le=1.0, description="-1 very negative .. 1 very positive")
    action_items: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("summary")
    @classmethod
    def single_line(cls, value: str) -> str:
        return " ".join(value.split())
