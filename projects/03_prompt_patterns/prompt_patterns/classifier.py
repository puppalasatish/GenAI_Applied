"""Few-shot intent classifier that ties the prompt patterns together."""

from __future__ import annotations

from dataclasses import dataclass, field

from genai_kit import LLMClient, Message
from prompt_patterns.few_shot import Example, FewShotSelector, format_examples
from prompt_patterns.system_prompt import (
    UNTRUSTED_RULE,
    SystemPrompt,
    looks_like_injection,
    wrap_untrusted,
)
from prompt_patterns.templates import PromptTemplate

USER_TEMPLATE = PromptTemplate(
    "{{examples}}\n\nInput: {{message}}\nIntent:",
    name="intent-user",
)


def build_system(labels: list[str]) -> str:
    return SystemPrompt(
        role="You classify customer messages for a note-taking app's help desk.",
        rules=[
            f"Choose exactly one intent from: {', '.join(labels)}.",
            "Reply with the intent name only, in lower case.",
            UNTRUSTED_RULE,
        ],
        output_format="A single intent name, e.g. billing",
    ).render()


@dataclass
class Prediction:
    label: str
    raw: str
    examples: list[Example] = field(default_factory=list)
    injection_flags: list[str] = field(default_factory=list)


class IntentClassifier:
    def __init__(self, client: LLMClient, labels: list[str], selector: FewShotSelector, k: int = 4):
        self.client = client
        self.labels = labels
        self.selector = selector
        self.k = k
        self.system = build_system(labels)

    def build_messages(self, message: str) -> tuple[list[Message], list[Example]]:
        examples = self.selector.select(message, self.k, token_budget=300)
        user = USER_TEMPLATE.render(
            examples=format_examples(examples) or "(no examples)",
            message=wrap_untrusted(message),
        )
        return [Message.system(self.system), Message.user(user)], examples

    def classify(self, message: str) -> Prediction:
        messages, examples = self.build_messages(message)
        raw = self.client.chat(messages, label="intent").text
        cleaned = raw.strip().lower()
        label = next((lab for lab in self.labels if lab in cleaned), "unknown")
        return Prediction(label, raw, examples, looks_like_injection(message))


def accuracy(classifier: IntentClassifier, dataset: list[Example]) -> float:
    hits = sum(classifier.classify(ex.input).label == ex.label for ex in dataset)
    return hits / len(dataset)
