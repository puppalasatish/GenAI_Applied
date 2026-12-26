"""Token budgeting: fit prompt sections and chat history into a context window."""

from __future__ import annotations

from dataclasses import dataclass, field

from genai_kit.accounting import CHARS_PER_TOKEN, estimate_tokens
from genai_kit.types import Message


class BudgetError(ValueError):
    pass


@dataclass
class Section:
    name: str
    text: str
    priority: int  # lower number = more important
    required: bool = False

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class BudgetReport:
    budget: int
    kept: list[Section] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    @property
    def used(self) -> int:
        return sum(s.tokens for s in self.kept)

    def text(self, order: list[str] | None = None) -> str:
        sections = self.kept
        if order:
            sections = sorted(self.kept, key=lambda s: order.index(s.name))
        return "\n\n".join(s.text for s in sections)

    def describe(self) -> str:
        return (
            f"used {self.used}/{self.budget} tokens; kept {[s.name for s in self.kept]}; "
            f"truncated {self.truncated}; dropped {self.dropped}"
        )


def truncate_to_tokens(text: str, max_tokens: int, marker: str = " [...]") -> str:
    max_chars = max_tokens * CHARS_PER_TOKEN - len(marker)
    if len(text) <= max_tokens * CHARS_PER_TOKEN:
        return text
    cut = text[: max(0, max_chars)]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut + marker


def fit_sections(sections: list[Section], budget: int, min_useful: int = 40) -> BudgetReport:
    """Greedy by priority: keep whole sections, truncate the first one that does not fit
    (if enough room is left to be useful), drop the rest. Required sections must fit."""
    report = BudgetReport(budget)
    remaining = budget
    for section in sorted(sections, key=lambda s: s.priority):
        if section.tokens <= remaining:
            report.kept.append(section)
            remaining -= section.tokens
        elif section.required:
            raise BudgetError(f"required section {section.name!r} does not fit in {budget}")
        elif remaining >= min_useful:
            short = Section(
                section.name, truncate_to_tokens(section.text, remaining), section.priority
            )
            report.kept.append(short)
            report.truncated.append(section.name)
            remaining -= short.tokens
        else:
            report.dropped.append(section.name)
    return report


def trim_history(messages: list[Message], max_tokens: int, keep_last: int = 2) -> list[Message]:
    """Drop the oldest non-system turns until the conversation fits.

    System messages and the last `keep_last` messages are always kept.
    """

    def size(msgs: list[Message]) -> int:
        return sum(estimate_tokens(m.content) + 4 for m in msgs)

    system = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    protected = rest[-keep_last:] if keep_last else []
    optional = rest[: len(rest) - len(protected)]
    while optional and size(system + optional + protected) > max_tokens:
        optional.pop(0)
    return system + optional + protected
