#!/bin/bash
# Part "ledger": refund shares by largest remainder so every entry sums to 0; balances drop zero accounts.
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
