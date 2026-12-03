"""Verify numeric report claims against JSON values and flag speculative wording."""

import json
import re
from decimal import Decimal
from pathlib import Path


_NUMBER = re.compile(
    r"(?:(?<!\d)[+\-−])?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+\-−]?\d+)?"
)
_FORBIDDEN = re.compile(r"\b(?:should|likely|probably|expected\s+to|will\s+improve)\b", re.I)
_RELATIVE_TOLERANCE = Decimal("0.005")
_ABSOLUTE_TOLERANCE = Decimal("0.01")


def _numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, Decimal) and value.is_finite():
        yield value


def check(report_text, json_paths):
    """Return the result, unmatched numbers, and reasons for failure."""
    evidence = []
    reasons = []
    for path in json_paths:
        try:
            data = json.loads(
                Path(path).read_text(encoding="utf-8"),
                parse_int=Decimal,
                parse_float=Decimal,
            )
            evidence.extend(_numbers(data))
        except (OSError, ValueError) as exc:
            reasons.append(f"Cannot read JSON evidence {path}: {exc}")

    unmatched = []
    for match in _NUMBER.finditer(report_text):
        value = Decimal(match[0].replace(",", "").replace("−", "-"))
        if not any(
            abs(value - actual) <= max(abs(actual) * _RELATIVE_TOLERANCE, _ABSOLUTE_TOLERANCE)
            for actual in evidence
        ):
            unmatched.append(int(value) if value.as_tuple().exponent == 0 else float(value))
            reasons.append(f"Unmatched number: {match[0]}")

    forbidden = [match[0] for match in _FORBIDDEN.finditer(report_text)]
    reasons.extend(f"Forbidden wording: {word}" for word in forbidden)
    return {
        "status": "fail" if reasons else "ok",
        "unmatched_numbers": unmatched,
        "reasons": reasons,
    }
