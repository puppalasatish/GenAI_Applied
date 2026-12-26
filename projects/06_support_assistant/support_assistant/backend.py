"""A fake order system exposed as tools. All data is fictional."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from genai_kit.tools import ToolRegistry

TODAY = date(2026, 3, 2)  # fixed "today" keeps refund decisions deterministic
REFUND_WINDOW_DAYS = 14


@dataclass(frozen=True)
class Order:
    id: str
    item: str
    kind: Literal["annual", "monthly", "gift_card"]
    amount_usd: float
    purchased: date
    status: Literal["processing", "shipped", "delivered", "cancelled"]


ORDERS = {
    o.id: o
    for o in [
        Order("ORD-12345", "Plus plan, annual", "annual", 40.0, date(2026, 2, 24), "delivered"),
        Order("ORD-20481", "Plus plan, annual", "annual", 40.0, date(2026, 1, 10), "delivered"),
        Order("ORD-31007", "Plus plan, monthly", "monthly", 4.0, date(2026, 2, 27), "delivered"),
        Order("ORD-45210", "Physical gift card", "gift_card", 40.0, date(2026, 2, 28), "shipped"),
    ]
}


@dataclass
class Ticket:
    id: str
    summary: str
    priority: str
    order_id: str | None = None


@dataclass
class SupportBackend:
    """Owns the tool registry and the tickets it creates (so tests can inspect them)."""

    tickets: list[Ticket] = field(default_factory=list)
    registry: ToolRegistry = field(default_factory=ToolRegistry)

    def __post_init__(self) -> None:
        self.registry.register(self.lookup_order)
        self.registry.register(self.check_refund_eligibility)
        self.registry.register(self.create_ticket)

    def lookup_order(self, order_id: str) -> dict:
        """Look up an order.

        Args:
            order_id: Order number such as ORD-12345.
        """
        order = ORDERS.get(order_id.strip().upper())
        if order is None:
            raise KeyError(f"no order {order_id}")
        return {
            "order_id": order.id,
            "item": order.item,
            "status": order.status,
            "purchased": order.purchased.isoformat(),
        }

    def check_refund_eligibility(self, order_id: str) -> dict:
        """Decide whether an order can be refunded, following the published billing policy.

        Args:
            order_id: Order number such as ORD-12345.
        """
        order = ORDERS.get(order_id.strip().upper())
        if order is None:
            raise KeyError(f"no order {order_id}")
        age = (TODAY - order.purchased).days
        if order.kind == "monthly":
            eligible, reason = False, "monthly subscriptions are not refunded"
        elif order.kind == "annual" and age <= REFUND_WINDOW_DAYS:
            eligible, reason = True, f"annual plan bought {age} days ago, inside the 14-day window"
        elif order.kind == "annual":
            eligible, reason = (
                False,
                f"annual plan bought {age} days ago, outside the 14-day window",
            )
        else:
            eligible, reason = False, "gift cards are replaced if damaged or lost, not refunded"
        return {"order_id": order.id, "eligible": eligible, "reason": reason}

    def create_ticket(
        self,
        summary: str,
        priority: Literal["low", "normal", "high"] = "normal",
        order_id: str | None = None,
    ) -> dict:
        """Open a ticket for the human support team.

        Args:
            summary: One-line description of the customer's problem.
            priority: How urgent the ticket is.
            order_id: Related order number, if any.
        """
        ticket = Ticket(f"T-{len(self.tickets) + 1:04d}", summary, priority, order_id)
        self.tickets.append(ticket)
        return {"ticket_id": ticket.id, "priority": priority}
