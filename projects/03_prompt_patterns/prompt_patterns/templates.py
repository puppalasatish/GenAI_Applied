"""Strict prompt templates with {{variable}} placeholders."""

from __future__ import annotations

import re
from dataclasses import dataclass

_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    """A template that fails loudly on missing or unexpected variables.

    `{{name}}` is used instead of `{name}` so JSON examples with braces can sit in
    the template without escaping.
    """

    template: str
    name: str = "prompt"

    @property
    def variables(self) -> set[str]:
        return set(_VAR.findall(self.template))

    def render(self, *, allow_extra: bool = False, **values: object) -> str:
        missing = self.variables - values.keys()
        if missing:
            raise TemplateError(f"{self.name}: missing variable(s) {sorted(missing)}")
        extra = values.keys() - self.variables
        if extra and not allow_extra:
            raise TemplateError(f"{self.name}: unexpected variable(s) {sorted(extra)}")
        return _VAR.sub(lambda m: str(values[m.group(1)]), self.template)

    def partial(self, **values: object) -> PromptTemplate:
        """Fill some variables now, the rest later."""
        text = _VAR.sub(
            lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0),
            self.template,
        )
        return PromptTemplate(text, self.name)
