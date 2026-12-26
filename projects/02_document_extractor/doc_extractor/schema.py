"""Invoice schema plus arithmetic consistency checks."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TOLERANCE = Decimal("0.01")


class LineItem(BaseModel):
    description: str = Field(min_length=1)
    quantity: Decimal = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    amount: Decimal = Field(ge=0)


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_number: str = Field(min_length=1)
    invoice_date: dt.date
    due_date: dt.date | None = None
    vendor_name: str
    customer_name: str | None = None
    currency: str = Field(pattern=r"^[A-Z]{3}$", description="ISO 4217 code, e.g. USD")
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: Decimal
    tax: Decimal = Decimal("0")
    total: Decimal

    @field_validator("currency", mode="before")
    @classmethod
    def upper_currency(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value


def check_consistency(invoice: Invoice) -> list[str]:
    """Business rules a schema cannot express. Returns human-readable issues."""
    issues = []
    for i, item in enumerate(invoice.line_items, start=1):
        expected = item.quantity * item.unit_price
        if abs(expected - item.amount) > TOLERANCE:
            issues.append(f"line {i}: {item.quantity} x {item.unit_price} != {item.amount}")
    items_sum = sum((item.amount for item in invoice.line_items), Decimal("0"))
    if abs(items_sum - invoice.subtotal) > TOLERANCE:
        issues.append(f"line items sum to {items_sum} but subtotal is {invoice.subtotal}")
    if abs(invoice.subtotal + invoice.tax - invoice.total) > TOLERANCE:
        issues.append(f"subtotal {invoice.subtotal} + tax {invoice.tax} != total {invoice.total}")
    if invoice.due_date and invoice.due_date < invoice.invoice_date:
        issues.append("due date is before invoice date")
    return issues
