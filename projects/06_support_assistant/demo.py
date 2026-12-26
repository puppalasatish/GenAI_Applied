"""Demo: a scripted customer conversation with the support assistant.

Run:  python projects/06_support_assistant/demo.py
"""

from __future__ import annotations

from support_assistant.assistant import Session, SupportAssistant
from support_assistant.mock_llm import support_brain

from genai_kit import LLMClient, ScriptedProvider, get_provider
from genai_kit.paths import HELPDESK_KB
from genai_kit.retrieval import KnowledgeBase

CONVERSATION = [
    "Hi there!",
    "How long is the password reset link valid?",
    "Where is my order?",
    "Sure, it's ORD-45210",
    "Can I get a refund for ORD-12345?",
    "And a refund for ORD-31007 too?",
    "Do you sell office chairs?",
    "This is the third time sync broke. I want to talk to a person.",
]


def main() -> None:
    client = LLMClient(get_provider(ScriptedProvider(handler=support_brain)))
    assistant = SupportAssistant(client, KnowledgeBase.from_folder(HELPDESK_KB))
    session = Session("demo")

    for text in CONVERSATION:
        reply = assistant.handle(session, text)
        print(f"\nCustomer: {text}")
        print(f"Assistant [{reply.route}]: {reply.text}")
        details = []
        if reply.sources:
            details.append("sources: " + "; ".join(reply.sources))
        if reply.tools:
            details.append("tools: " + ", ".join(reply.tools))
        if details:
            print("  (" + " | ".join(details) + ")")

    print("\nTickets created:")
    for ticket in assistant.backend.tickets:
        print(f"  {ticket.id} [{ticket.priority}] {ticket.summary}")
    print(f"\n{client.cost.summary()}")


if __name__ == "__main__":
    main()
