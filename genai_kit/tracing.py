"""Lightweight tracing (nested spans) and logging setup."""

from __future__ import annotations

import itertools
import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_LOGGING_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger; level comes from GENAI_LOG_LEVEL (default WARNING)."""
    global _LOGGING_CONFIGURED
    if not _LOGGING_CONFIGURED:
        logging.basicConfig(
            level=os.getenv("GENAI_LOG_LEVEL", "WARNING").upper(),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        _LOGGING_CONFIGURED = True
    return logging.getLogger(f"genai.{name}")


@dataclass
class Span:
    name: str
    span_id: str
    parent_id: str | None
    start: float
    end: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        return 0.0 if self.end is None else (self.end - self.start) * 1000

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)


class Tracer:
    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._ids = itertools.count(1)
        self._stack: list[Span] = []
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        parent = self._stack[-1].span_id if self._stack else None
        span = Span(name, f"s{next(self._ids)}", parent, self._clock(), attributes=attributes)
        self.spans.append(span)
        self._stack.append(span)
        try:
            yield span
        except BaseException as exc:
            span.status = "error"
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.end = self._clock()
            self._stack.pop()

    def find(self, name: str) -> list[Span]:
        return [s for s in self.spans if s.name == name]

    def export_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for span in self.spans:
                fh.write(json.dumps(asdict(span), default=str) + "\n")
        return path

    def render(self) -> str:
        """Indented tree of spans, useful in demos and debugging."""
        depth: dict[str | None, int] = {None: -1}
        lines = []
        for span in self.spans:
            level = depth[span.parent_id] + 1
            depth[span.span_id] = level
            flag = "" if span.status == "ok" else f" [{span.status}: {span.error}]"
            lines.append(f"{'  ' * level}- {span.name} ({span.duration_ms:.1f} ms){flag}")
        return "\n".join(lines)
