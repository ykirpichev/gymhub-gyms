"""Orders for a day, from a seed (loadtest.py's; the hidden check has other days): carts that exercise every
pricing rule, coupons, and refunds."""

import random

CATALOG = [("apple", "food"), ("bread", "food"), ("novel", "books"), ("atlas", "books"), ("mug", "standard"),
           ("lamp", "standard"), ("cable", "standard"), ("gift25", "gift_card"), ("gift50", "gift_card"),
           ("tea", "food"), ("poster", "art")]


def day(seed, n=30):
    rng = random.Random(seed)
    orders = []
    for i in range(n):
        lines = []
        for sku, category in rng.sample(CATALOG, rng.randint(0 if i == 0 else 1, 4)):
            unit = 2500 if sku == "gift25" else 5000 if sku == "gift50" else rng.choice([5, 99, 150, 333, 1999, 2499, 4250])
            lines.append({"sku": sku, "qty": rng.randint(1, 7), "unit": unit, "category": category,
                          "multibuy": category in ("food", "books") and rng.random() < 0.5})
        refunds = [] if rng.random() < 0.6 else [[1, rng.choice([2, 3, 4])]] + ([[1, 5]] if rng.random() < 0.5 else [])
        orders.append({"id": f"{seed}-{i}", "lines": lines, "coupon": rng.choice([0, 0, 10, 15, 25, 33, 50]), "refunds": refunds})
    return orders
