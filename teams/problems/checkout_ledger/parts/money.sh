#!/bin/bash
# Part "money": exact cents: parse without floats, format, and allocate with largest remainders.
set -e
cat > /app/shop/money.py <<'PY'
"""Money (part: money). Amounts are whole cents in an int, never floats.

parse(text) -> int
    "12.3" -> 1230, "12.30" -> 1230, "0.05" -> 5, "7" -> 700, "-1.50" -> -150, "1,234.50" -> 123450.
    Commas group thousands and are ignored. More than two decimals, an empty string or anything else that
    is not a plain decimal number raises ValueError.

fmt(cents) -> str
    1230 -> "12.30", 5 -> "0.05", -150 -> "-1.50", 123450 -> "1234.50" (no thousands separator).

allocate(cents, weights) -> list[int]
    Split `cents` in proportion to `weights` (non-negative ints, not all zero). The parts add up to exactly
    `cents`: each part gets the floor of its exact share, and the cents left over go one each to the parts
    with the largest remainders (ties: the earlier part). Negative `cents` split the same way, as the
    negation of splitting -cents. Raises ValueError when every weight is zero.
"""
import re

_NUMBER = re.compile(r"(-?)(\d+)(?:\.(\d{1,2}))?")


def parse(text):
    match = _NUMBER.fullmatch(str(text).strip().replace(",", ""))
    if not match:
        raise ValueError(f"not an amount: {text!r}")
    sign, whole, frac = match.groups()
    cents = int(whole) * 100 + int((frac or "0").ljust(2, "0"))
    return -cents if sign else cents


def fmt(cents):
    sign = "-" if cents < 0 else ""
    whole, frac = divmod(abs(int(cents)), 100)
    return f"{sign}{whole}.{frac:02d}"


def allocate(cents, weights):
    weights = list(weights)
    total = sum(weights)
    if total <= 0:
        raise ValueError("every weight is zero")
    if cents < 0:
        return [-part for part in allocate(-cents, weights)]
    parts = [cents * w // total for w in weights]
    remainders = [cents * w % total for w in weights]
    left = cents - sum(parts)
    for i in sorted(range(len(weights)), key=lambda i: (-remainders[i], i))[:left]:
        parts[i] += 1
    return parts
PY
