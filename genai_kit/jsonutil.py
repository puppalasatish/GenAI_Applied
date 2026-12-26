"""Pull JSON out of free-form model output."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)


class JSONExtractionError(ValueError):
    pass


def extract_json(text: str) -> Any:
    """Parse JSON from raw text, a fenced code block, or the first {...}/[...] found.

    Models often wrap JSON in prose or markdown fences; this handles the common
    cases without trying to "fix" genuinely malformed JSON.
    """
    if text is None:
        raise JSONExtractionError("no text to parse")
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    for block in _FENCE.findall(stripped):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue
    decoder = json.JSONDecoder()
    for i, ch in enumerate(stripped):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(stripped, i)
                return value
            except json.JSONDecodeError:
                continue
    raise JSONExtractionError(f"no valid JSON found in model output: {stripped[:80]!r}")
