"""Demo: triage support tickets into a validated Pydantic model.

Run:  python projects/01_structured_output/demo.py
"""

from __future__ import annotations

from structured_output.mock_llm import triage_handler
from structured_output.models import TicketTriage
from structured_output.strategies import compare, render_table

from genai_kit import LLMClient, Message, ScriptedProvider, get_provider
from genai_kit.structured import generate_structured

TICKETS = [
    "I was charged twice for my Plus subscription this month. This is unacceptable.",
    "Sync has not worked on my tablet since yesterday, notes are stuck. Urgent, I have an exam!",
    "Love the new editor! Would be great to have a dark mode for the export preview.",
]

# Offline, the first reply is deliberately broken so the repair loop is visible.
BROKEN_FIRST_REPLY = '{"category": "billing", "summary": "Charged twice"}'


def main() -> None:
    offline = ScriptedProvider([BROKEN_FIRST_REPLY], handler=triage_handler)
    client = LLMClient(get_provider(offline))
    system = Message.system("You triage customer support tickets for a note-taking app.")

    for ticket in TICKETS:
        result = generate_structured(client, TicketTriage, [system, Message.user(ticket)])
        print(f"\nTicket: {ticket}")
        for failed in result.failed_attempts:
            print(f"  attempt rejected -> {failed.error.splitlines()[0]}")
        print(f"  {result.value.model_dump_json()}")

    print("\nWhich parsing strategy survives which failure mode?\n")
    print(render_table(compare(TicketTriage)))
    print(f"\n{client.cost.summary()}")


if __name__ == "__main__":
    main()
