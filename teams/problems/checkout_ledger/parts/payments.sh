#!/bin/bash
# Part "payments": one idempotency key per charge, look it up after a timeout, never a new key; refunds capped.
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
