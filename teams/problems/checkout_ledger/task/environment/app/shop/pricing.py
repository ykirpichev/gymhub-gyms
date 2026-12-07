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


def price(lines, coupon_percent=0):
    out, goods, tax_base = [], 0, 0
    for line in lines:
        gross = line["qty"] * line["unit"]
        free = line["qty"] // 3 if line.get("multibuy") else 0
        multibuy = free * line["unit"]
        coupon = round(gross * coupon_percent / 100)
        net = gross - multibuy - coupon
        out.append({"sku": line["sku"], "gross": gross, "multibuy": multibuy, "coupon": coupon, "net": net, "tax": 0})
        goods += net
        tax_base += gross * TAX_RATES.get(line["category"], 20)
    tax = round(tax_base / 100)
    if out:
        out[0]["tax"] = tax
    shipping = 0 if sum(l["gross"] for l in out) >= FREE_SHIPPING_FROM else SHIPPING
    return {"lines": out, "goods": goods, "tax": tax, "shipping": shipping, "total": goods + tax + shipping}
