"""Scripted brain: a regex invoice reader that answers the extraction prompt with JSON.

It is intentionally simple. Its job is to let the pipeline (validation,
consistency checks, recheck round, review flag) run offline end to end.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from genai_kit.types import Message

_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y", "%d %B %Y", "%d %b %Y", "%b %d, %Y")
_ITEM = re.compile(r"^\s*(.+?)\s{2,}(\d+(?:\.\d+)?)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s*$")
_MONEY = r"([\d,]+\.\d{2})"


def parse_date(raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip()
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return raw


def _find(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else None


def _money(value: str | None) -> str | None:
    return value.replace(",", "") if value else None


def read_invoice(text: str) -> dict[str, Any]:
    lines = [line for line in text.splitlines() if line.strip()]
    items = []
    for line in lines:
        match = _ITEM.match(line)
        if match and not line.lower().startswith("description"):
            items.append(
                {
                    "description": match.group(1).strip(),
                    "quantity": match.group(2),
                    "unit_price": _money(match.group(3)),
                    "amount": _money(match.group(4)),
                }
            )
    currency = _find(r"^Total(?: Due)?:\s*[\d,]+\.\d{2}\s*([A-Z]{3})", text) or _find(
        r"^Currency:\s*([A-Za-z]{3})", text
    )
    return {
        "invoice_number": _find(r"^Invoice (?:Number|No|#)\.?:?\s*([A-Z0-9-]+)", text),
        "invoice_date": parse_date(_find(r"^(?:Invoice )?Date:\s*(.+)$", text)),
        "due_date": parse_date(_find(r"^Due(?: Date)?:\s*(.+)$", text)),
        "vendor_name": lines[0].strip() if lines else None,
        "customer_name": _find(r"^Bill(?:ed)? To:\s*(.+)$", text),
        "currency": currency or "USD",
        "line_items": items,
        "subtotal": _money(_find(rf"^Subtotal:\s*{_MONEY}", text)),
        "tax": _money(_find(rf"^(?:Tax|VAT)[^:]*:\s*{_MONEY}", text)) or "0.00",
        "total": _money(_find(rf"^Total(?: Due)?:\s*{_MONEY}", text)),
    }


def invoice_handler(messages: list[Message], tools: Any = None) -> str:
    first_user = next(m.content for m in messages if m.role == "user")
    match = re.search(r"<document>\n(.*)\n</document>", first_user, re.DOTALL)
    return json.dumps(read_invoice(match.group(1) if match else first_user))
