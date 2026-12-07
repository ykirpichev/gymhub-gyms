"""The verifier's reference money, pricing and ledger (root only; the workspace never sees it)."""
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


def sale(order):
    out = [("cash", order["total"]), ("revenue", -order["goods"]), ("tax_payable", -order["tax"]),
           ("shipping_income", -order["shipping"])]
    return [p for p in out if p[1]]


def refund(order, cents):
    goods, tax, shipping = allocate(cents, [order["goods"], order["tax"], order["shipping"]])
    out = [("cash", -cents), ("revenue", goods), ("tax_payable", tax), ("shipping_income", shipping)]
    return [p for p in out if p[1]]


def balances(postings):
    out = {}
    for account, cents in postings:
        out[account] = out.get(account, 0) + cents
    return {account: cents for account, cents in out.items() if cents}
