"""Checkout: price each order, charge it once, post it to the ledger, then its refunds. Shared: nobody owns
it, and the fix is not here (the hidden check replays other days with its own copy of this file).

run(gw, orders) -> {"orders": [{id, goods, tax, shipping, total}], "postings": [...], "balances": {...}}
    orders: [{id, lines, coupon, refunds: [[num, den], ...]}]; refund k gives back total * num // den
    cents (at least 1).
"""

from shop import ledger, payments, pricing


def run(gw, orders):
    out, postings = [], []
    for order in orders:
        priced = pricing.price(order["lines"], order.get("coupon", 0))
        if priced["total"] > 0:
            payments.capture(gw, order["id"], priced["total"])
        postings += ledger.sale(priced)
        refunded = 0
        for n, (num, den) in enumerate(order.get("refunds") or [], start=1):
            cents = max(1, priced["total"] * num // den)
            if priced["total"] <= 0 or refunded + cents > priced["total"]:
                break
            payments.refund(gw, order["id"], n, cents, priced["total"], refunded)
            refunded += cents
            postings += ledger.refund(priced, cents)
        out.append({"id": order["id"], **{k: priced[k] for k in ("goods", "tax", "shipping", "total")}, "refunded": refunded})
    return {"orders": out, "postings": postings, "balances": ledger.balances(postings)}
