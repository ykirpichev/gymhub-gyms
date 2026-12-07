#!/bin/bash
# Part "pricing": POLICY.md step by step: coupon after 3 for 2 and never on gift cards, half-even coupon, per-line half-up tax on net, shipping on goods.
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
