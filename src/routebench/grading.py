"""Grading and validation of model replies.

Two separate checks are applied to every reply:

* ``validate`` checks the reply's *format* only (is it one number, valid JSON with the
  right keys, one of the allowed labels, a short answer). It never looks at the
  reference answer, so a router can use it in production, where no reference exists.
  The cascade strategy uses it to decide when to escalate.
* ``grade`` compares the reply with the reference answer.

Each reply ends up with one outcome: correct, wrong_answer, invalid_format or
provider_error.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from .dataset import Item

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
OUTCOMES = ["correct", "wrong_answer", "invalid_format", "provider_error"]


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalise_answer(text: str) -> str:
    t = _strip_accents(text).strip().lower()
    t = re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", t)
    t = t.strip(" \t\n\"'`*.")
    t = re.sub(r"^(the|a|an)\s+", "", t)
    return re.sub(r"\s+", " ", t)


def _parse_number(text: str) -> float | None:
    t = text.strip().replace("RM", "").replace("$", "").replace("%", "")
    found = NUMBER_RE.findall(t)
    if len(found) != 1:
        return None
    # the number must be essentially the whole reply
    leftover = NUMBER_RE.sub("", t).strip(" .")
    if len(leftover) > 3:
        return None
    try:
        return float(found[0].replace(",", ""))
    except ValueError:
        return None


def _parse_json(text: str) -> dict | None:
    t = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if fence:
        t = fence.group(1)
    try:
        obj = json.loads(t)
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def validate(item: Item, text: str) -> bool:
    """Format check that does not use the reference answer."""
    if not text or not text.strip():
        return False
    if item.answer_type == "number":
        return _parse_number(text) is not None
    if item.answer_type == "json":
        obj = _parse_json(text)
        return obj is not None and set(item.reference.keys()) <= set(obj.keys())
    if item.answer_type == "label":
        return normalise_answer(text) in {normalise_answer(x) for x in item.labels}
    if item.answer_type == "text":
        return 0 < len(normalise_answer(text).split()) <= 8
    raise ValueError(f"unknown answer_type {item.answer_type}")


def _values_match(expected: Any, got: Any, tol: float) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return abs(float(got) - float(expected)) <= tol + 1e-9
        except (TypeError, ValueError):
            return False
    return normalise_answer(str(got)) == normalise_answer(str(expected))


def is_correct(item: Item, text: str) -> bool:
    if item.answer_type == "number":
        x = _parse_number(text)
        return x is not None and abs(x - float(item.reference)) <= item.tolerance + 1e-9
    if item.answer_type == "json":
        obj = _parse_json(text)
        if obj is None:
            return False
        return all(k in obj and _values_match(v, obj[k], item.tolerance) for k, v in item.reference.items())
    if item.answer_type == "label":
        return normalise_answer(text) == normalise_answer(item.reference)
    if item.answer_type == "text":
        ans = normalise_answer(text)
        for alias in item.reference:
            a = normalise_answer(alias)
            if ans == a or re.search(rf"\b{re.escape(a)}\b", ans):
                return True
        return False
    raise ValueError(f"unknown answer_type {item.answer_type}")


def grade(item: Item, text: str, error: str | None) -> tuple[str, bool]:
    """Return (outcome, valid_format)."""
    if error:
        return "provider_error", False
    valid = validate(item, text)
    if not valid:
        return "invalid_format", False
    return ("correct" if is_correct(item, text) else "wrong_answer"), True


def format_reference(item: Item) -> str:
    """The reference answer written the way a well-behaved model would reply."""
    ref = item.reference
    if item.answer_type == "number":
        return f"{ref:.2f}" if item.tolerance and abs(ref - round(ref)) > 1e-9 else str(int(round(ref)))
    if item.answer_type == "json":
        return json.dumps(ref, ensure_ascii=False)
    if item.answer_type == "text":
        return ref[0]
    return str(ref)
