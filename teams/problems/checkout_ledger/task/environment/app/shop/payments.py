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

from shop.gateway import Duplicate, Timeout  # noqa: F401


def capture(gw, order_id, cents):
    for attempt in range(4):
        key = f"charge-{order_id}-{attempt}"
        try:
            gw.charge(key, cents)
            return key
        except Timeout:
            continue
    raise Timeout(order_id)


def refund(gw, order_id, n, cents, captured, refunded):
    key = f"refund-{order_id}-{n}"
    for _attempt in range(4):
        try:
            gw.refund(key, cents)
            return key
        except Timeout:
            continue
    raise Timeout(order_id)
