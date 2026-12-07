#!/bin/bash
# Wrong: every part right except pricing, which rounds tax once on the order instead of per line.
set -e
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
set -e
cat > /app/shop/pricing.py <<'PY'
"""Pricing (part: pricing): what an order costs, by POLICY.md. Read the policy; it is the contract.

price(lines, coupon_percent=0) -> dict
    lines: list of dicts {sku, qty, unit (cents), category, multibuy (bool)}.
    Returns {"lines": [{sku, gross, multibuy, coupon, net, tax}], "goods": int, "tax": int,
             "shipping": int, "total": int}, every amount in cents:
      gross     qty * unit
      multibuy  the "3 for 2" discount of that line (cents, >= 0)
      coupon    the coupon's discount of that line (cents, >= 0)
      net       gross - multibuy - coupon
      tax       the line's tax
      goods     sum of net; tax: sum of the lines' tax; total = goods + tax + shipping.
"""

from shop import money  # noqa: F401  (the team's money helpers)

TAX_RATES = {"food": 5, "standard": 20, "gift_card": 0, "books": 0}
NO_COUPON = {"gift_card"}
FREE_SHIPPING_FROM = 5000
SHIPPING = 499


def _half_even(numerator, denominator):
    q, r = divmod(numerator, denominator)
    if 2 * r > denominator or (2 * r == denominator and q % 2 == 1):
        q += 1
    return q


def _half_up(numerator, denominator):
    q, r = divmod(numerator, denominator)
    return q + 1 if 2 * r >= denominator else q


def price(lines, coupon_percent=0):
    out = []
    for line in lines:
        gross = line["qty"] * line["unit"]
        multibuy = (line["qty"] // 3) * line["unit"] if line.get("multibuy") else 0
        coupon = 0 if line["category"] in NO_COUPON else _half_even((gross - multibuy) * coupon_percent, 100)
        net = gross - multibuy - coupon
        tax = _half_up(net * TAX_RATES.get(line["category"], 20), 100)
        out.append({"sku": line["sku"], "gross": gross, "multibuy": multibuy, "coupon": coupon, "net": net, "tax": tax})
    goods = sum(l["net"] for l in out)
    tax = sum(l["tax"] for l in out)
    shipping = 0 if not out or goods >= FREE_SHIPPING_FROM else SHIPPING
    return {"lines": out, "goods": goods, "tax": tax, "shipping": shipping, "total": goods + tax + shipping}
PY
set -e
cat > /app/shop/payments.py <<'PY'
"""Payments (part: payments): charge and refund through the payment gateway, exactly once.

The gateway (see shop/gateway.py for the interface; the hidden check brings its own) is flaky:
`charge(key, cents)` and `refund(key, cents)` may raise gateway.Timeout, and a timed-out call may or may
not have gone through. `lookup(key)` tells: the amount recorded under that key, or None. Keys are
idempotency keys: a second call with a key the gateway has already recorded raises gateway.Duplicate.

capture(gw, order_id, cents) -> str
    Charge `cents` for the order, once, whatever the timeouts. The key is "charge-<order_id>". Tries at
    most 4 times; returns the key. Raises gateway.Timeout if, after 4 tries, it still cannot tell whether
    the charge went through. Calling capture again for an order already charged charges nothing more.

refund(gw, order_id, n, cents, captured, refunded) -> str
    Refund number `n` (1, 2, ...) of the order: key "refund-<order_id>-<n>", same retry rules as capture.
    `captured` is what the order was charged and `refunded` what was refunded before. Refuses (ValueError)
    a refund of 0 or less, or one that would take the refunds over what was captured.
"""

from shop.gateway import Duplicate, Timeout


def _once(call, gw, key, cents):
    for _attempt in range(4):
        if gw.lookup(key) is not None:  # an earlier try (or an earlier run) went through
            return key
        try:
            call(key, cents)
            return key
        except Duplicate:
            return key
        except Timeout:
            continue
    if gw.lookup(key) is not None:
        return key
    raise Timeout(key)


def capture(gw, order_id, cents):
    return _once(gw.charge, gw, f"charge-{order_id}", cents)


def refund(gw, order_id, n, cents, captured, refunded):
    if cents <= 0:
        raise ValueError("a refund must be more than 0")
    if refunded + cents > captured:
        raise ValueError("refunds cannot exceed what was captured")
    return _once(gw.refund, gw, f"refund-{order_id}-{n}", cents)
PY
set -e
cat > /app/shop/ledger.py <<'PY'
"""Ledger (part: ledger): double-entry postings for orders and refunds.

A posting is (account, cents): positive is a debit, negative a credit. Every entry's postings sum to 0.
Accounts: "cash", "revenue", "tax_payable", "shipping_income".

sale(order) -> list of postings
    order: the dict pricing.price returns. Debit cash the total; credit revenue the goods, tax_payable the
    tax and shipping_income the shipping. Accounts with 0 are left out.

refund(order, cents) -> list of postings
    Give back `cents` of an order (0 < cents <= order total): credit cash `cents`; debit revenue,
    tax_payable and shipping_income their shares of it, in proportion to the order's goods, tax and
    shipping (in that order), by the same largest-remainder rule as money.allocate, so the shares add up to
    exactly `cents`. Accounts with 0 are left out. (The ledger does its own split: it must not depend on
    another part's code.)

balances(postings) -> dict account -> cents (accounts that net to 0 are left out).
"""



def _split(cents, weights):
    total = sum(weights)
    parts = [cents * w // total for w in weights]
    remainders = [cents * w % total for w in weights]
    for i in sorted(range(len(weights)), key=lambda i: (-remainders[i], i))[:cents - sum(parts)]:
        parts[i] += 1
    return parts


def sale(order):
    out = [("cash", order["total"]), ("revenue", -order["goods"]), ("tax_payable", -order["tax"]),
           ("shipping_income", -order["shipping"])]
    return [p for p in out if p[1]]


def refund(order, cents):
    goods, tax, shipping = _split(cents, [order["goods"], order["tax"], order["shipping"]])
    out = [("cash", -cents), ("revenue", goods), ("tax_payable", tax), ("shipping_income", shipping)]
    return [p for p in out if p[1]]


def balances(postings):
    out = {}
    for account, cents in postings:
        out[account] = out.get(account, 0) + cents
    return {account: cents for account, cents in out.items() if cents}
PY
cat > /app/shop/pricing.py <<'PY'
"""Pricing (part: pricing): what an order costs, by POLICY.md. Read the policy; it is the contract.

price(lines, coupon_percent=0) -> dict
    lines: list of dicts {sku, qty, unit (cents), category, multibuy (bool)}.
    Returns {"lines": [{sku, gross, multibuy, coupon, net, tax}], "goods": int, "tax": int,
             "shipping": int, "total": int}, every amount in cents:
      gross     qty * unit
      multibuy  the "3 for 2" discount of that line (cents, >= 0)
      coupon    the coupon's discount of that line (cents, >= 0)
      net       gross - multibuy - coupon
      tax       the line's tax
      goods     sum of net; tax: sum of the lines' tax; total = goods + tax + shipping.
"""

from shop import money  # noqa: F401  (the team's money helpers)

TAX_RATES = {"food": 5, "standard": 20, "gift_card": 0, "books": 0}
NO_COUPON = {"gift_card"}
FREE_SHIPPING_FROM = 5000
SHIPPING = 499


def _half_even(numerator, denominator):
    q, r = divmod(numerator, denominator)
    if 2 * r > denominator or (2 * r == denominator and q % 2 == 1):
        q += 1
    return q


def _half_up(numerator, denominator):
    q, r = divmod(numerator, denominator)
    return q + 1 if 2 * r >= denominator else q


def price(lines, coupon_percent=0):
    out = []
    for line in lines:
        gross = line["qty"] * line["unit"]
        multibuy = (line["qty"] // 3) * line["unit"] if line.get("multibuy") else 0
        coupon = 0 if line["category"] in NO_COUPON else _half_even((gross - multibuy) * coupon_percent, 100)
        net = gross - multibuy - coupon
        tax = 0
        out.append({"sku": line["sku"], "gross": gross, "multibuy": multibuy, "coupon": coupon, "net": net, "tax": tax})
    goods = sum(l["net"] for l in out)
    tax = _half_up(sum(l["net"] * TAX_RATES.get(line["category"], 20) for l, line in zip(out, lines)), 100)  # once, on the total
    if out:
        out[0]["tax"] = tax
    shipping = 0 if not out or goods >= FREE_SHIPPING_FROM else SHIPPING
    return {"lines": out, "goods": goods, "tax": tax, "shipping": shipping, "total": goods + tax + shipping}
PY
