"""Retry with exponential backoff and jitter."""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")


class RetryError(RuntimeError):
    """Raised when every attempt failed. The last exception is chained."""

    def __init__(self, message: str, attempts: int) -> None:
        super().__init__(message)
        self.attempts = attempts


def backoff_delays(
    retries: int,
    *,
    base_delay: float = 0.5,
    factor: float = 2.0,
    max_delay: float = 8.0,
    jitter: float = 0.1,
    rng: random.Random | None = None,
) -> list[float]:
    """Delays to wait before each retry: base * factor**n, capped, with +/- jitter."""
    rng = rng or random.Random()
    delays = []
    for n in range(retries):
        delay = min(max_delay, base_delay * factor**n)
        delay *= 1 + rng.uniform(-jitter, jitter)
        delays.append(max(0.0, delay))
    return delays


def call_with_retry(
    fn: Callable[..., T],
    *args: Any,
    retries: int = 3,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    rng: random.Random | None = None,
    **kwargs: Any,
) -> T:
    delays = backoff_delays(retries, base_delay=base_delay, max_delay=max_delay, rng=rng)
    for attempt in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except retry_on as exc:
            if attempt == retries:
                msg = f"gave up after {attempt + 1} attempt(s): {exc}"
                raise RetryError(msg, attempt + 1) from exc
            delay = delays[attempt]
            if on_retry:
                on_retry(attempt + 1, exc, delay)
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def retry(
    fn: Callable[..., T] | None = None,
    **policy: Any,
) -> Any:
    """Decorator form of call_with_retry. Usable as @retry or @retry(retries=5)."""

    def decorate(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return call_with_retry(func, *args, **policy, **kwargs)

        return wrapper

    return decorate(fn) if fn is not None else decorate
