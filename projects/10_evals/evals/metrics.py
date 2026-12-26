"""Cheap, deterministic metrics. Use these first; reach for an LLM judge only when needed."""

from __future__ import annotations

import re
import string
from collections import Counter

_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(text: str) -> str:
    text = re.sub(r"\[\d+\]", " ", text.lower())  # drop citation markers
    return " ".join(text.translate(_PUNCT).split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def contains_all(prediction: str, phrases: list[str]) -> float:
    """Fraction of required phrases present (case-insensitive)."""
    if not phrases:
        return 1.0
    text = prediction.lower()
    return sum(p.lower() in text for p in phrases) / len(phrases)


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def numbers_supported(answer: str, context: str) -> float:
    """1.0 if every number in the answer also appears in the context (a hallucination check)."""
    numbers = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\[\d+\]", "", answer)))
    if not numbers:
        return 1.0
    available = set(re.findall(r"\d+(?:\.\d+)?", context))
    return float(numbers <= available)
