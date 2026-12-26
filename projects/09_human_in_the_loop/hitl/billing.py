"""Billing tools. Sensitive ones are flagged so the workflow asks a person first."""

from __future__ import annotations

from dataclasses import dataclass, field

from genai_kit.tools import ToolRegistry

ORDERS = {
    "ORD-12345": {"item": "Plus plan, annual", "paid_usd": 40.0},
    "ORD-20481": {"item": "Team plan, 5 seats, annual", "paid_usd": 480.0},
    "ORD-31007": {"item": "Plus plan, monthly", "paid_usd": 4.0},
}


@dataclass
class Billing:
    refunds: list[dict] = field(default_factory=list)
    registry: ToolRegistry = field(default_factory=ToolRegistry)

    def __post_init__(self) -> None:
        self.registry.register(self.lookup_order)
        self.registry.register(self.issue_refund, sensitive=True)

    def lookup_order(self, order_id: str) -> dict:
        """Look up what was bought and how much was paid.

        Args:
            order_id: Order number such as ORD-12345.
        """
        if order_id not in ORDERS:
            raise KeyError(f"no order {order_id}")
        return {"order_id": order_id, **ORDERS[order_id]}

    def issue_refund(self, order_id: str, amount_usd: float, reason: str) -> dict:
        """Refund money to the customer. Irreversible.

        Args:
            order_id: Order number such as ORD-12345.
            amount_usd: Amount to refund in US dollars.
            reason: Short justification recorded with the refund.
        """
        paid = ORDERS[order_id]["paid_usd"]
        if amount_usd <= 0 or amount_usd > paid:
            raise ValueError(f"amount must be between 0 and the {paid} USD paid")
        refund = {"refund_id": f"RF-{len(self.refunds) + 1:03d}", "order_id": order_id}
        self.refunds.append({**refund, "amount_usd": amount_usd, "reason": reason})
        return {**refund, "amount_usd": amount_usd}
