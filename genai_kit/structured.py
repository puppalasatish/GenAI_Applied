"""Structured output: ask for JSON matching a Pydantic model, validate, repair on failure."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from genai_kit.client import LLMClient
from genai_kit.jsonutil import JSONExtractionError, extract_json
from genai_kit.types import Message

M = TypeVar("M", bound=BaseModel)


@dataclass
class FailedAttempt:
    raw: str
    error: str


@dataclass
class StructuredResult(Generic[M]):
    value: M
    failed_attempts: list[FailedAttempt] = field(default_factory=list)

    @property
    def attempts(self) -> int:
        return len(self.failed_attempts) + 1


class StructuredOutputError(RuntimeError):
    def __init__(self, message: str, failed_attempts: list[FailedAttempt]) -> None:
        super().__init__(message)
        self.failed_attempts = failed_attempts


def format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)


def schema_instructions(model_cls: type[BaseModel]) -> str:
    schema = json.dumps(model_cls.model_json_schema(), separators=(",", ":"))
    return (
        "Respond with a single JSON object and nothing else. "
        f"It must validate against this JSON schema:\n{schema}"
    )


def repair_prompt(error: str) -> str:
    return (
        "Your previous reply could not be used. Problems found:\n"
        f"{error}\n"
        "Reply again with only the corrected JSON object."
    )


def parse_model(model_cls: type[M], text: str) -> M:
    """Extract JSON from text and validate it. Raises JSONExtractionError/ValidationError."""
    return model_cls.model_validate(extract_json(text))


def generate_structured(
    client: LLMClient,
    model_cls: type[M],
    messages: list[Message],
    *,
    max_attempts: int = 3,
    add_schema: bool = True,
    label: str = "structured",
) -> StructuredResult[M]:
    """Call the model until its reply validates against `model_cls`.

    Each failure is fed back to the model as a short, specific error list,
    which is usually enough for it to fix a missing field or a bad enum value.
    """
    convo = list(messages)
    if add_schema:
        convo.insert(0, Message.system(schema_instructions(model_cls)))
    failed: list[FailedAttempt] = []
    for attempt in range(1, max_attempts + 1):
        completion = client.chat(convo, json_mode=True, label=f"{label}.attempt{attempt}")
        try:
            return StructuredResult(parse_model(model_cls, completion.text), failed)
        except JSONExtractionError as exc:
            error = f"- not valid JSON: {exc}"
        except ValidationError as exc:
            error = format_validation_error(exc)
        failed.append(FailedAttempt(completion.text, error))
        convo += [Message.assistant(completion.text), Message.user(repair_prompt(error))]
    raise StructuredOutputError(
        f"no valid {model_cls.__name__} after {max_attempts} attempt(s)", failed
    )
