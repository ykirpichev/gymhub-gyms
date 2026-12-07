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


def parse(text):
    return int(float(text) * 100)


def fmt(cents):
    return "%.2f" % (cents / 100)


def allocate(cents, weights):
    total = sum(weights)
    return [round(cents * w / total) for w in weights]
