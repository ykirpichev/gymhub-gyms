"""The team's integration check: python3 loadtest.py

Prices POLICY.md's worked examples (examples.json), then replays three days of orders through the
checkout with a flaky fake gateway and checks what finance checks: every order charged once, refunds never
over the charge, and a ledger that balances with the gateway to the cent. The hidden check does the same
on other days, with a differently flaky gateway, and also tests each module on its own.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import days  # noqa: E402
from shop import checkout, gateway, money  # noqa: E402

problems = []


def expect(ok, what):
    if not ok:
        problems.append(what)


# money: the basics
for text, cents in (("12.30", 1230), ("1,234.50", 123450), ("0.29", 29), ("-1.50", -150)):
    try:
        expect(money.parse(text) == cents, f"money.parse({text!r}) should be {cents}")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"money.parse({text!r}) raised {type(exc).__name__}")
expect(money.fmt(5) == "0.05", "money.fmt(5) should be '0.05'")
expect(sum(money.allocate(100, [1, 1, 1])) == 100, "money.allocate(100, [1, 1, 1]) loses cents")

# pricing: the policy's worked examples
from shop import pricing  # noqa: E402

for example in json.loads((HERE / "examples.json").read_text()):
    got = pricing.price([dict(line) for line in example["lines"]], example["coupon_percent"])
    expect(got == example["expected"], f"pricing: {example['what']}: total {got.get('total')}, policy says {example['expected']['total']}")

# whole days through the checkout
for seed in (1, 2, 3):
    gw = gateway.FakeGateway(seed=seed, flaky=0.3)
    orders = days.day(seed)
    try:
        day = checkout.run(gw, orders)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"day {seed}: checkout raised {type(exc).__name__}: {exc}")
        continue
    ids = {o["id"] for o in orders}
    keys = {f"charge-{i}" for i in ids} | {f"refund-{i}-{n}" for o in orders for i in [o["id"]] for n in range(1, 4)}
    stray = sorted(k for k in gw.records if k not in keys)
    expect(not stray, f"day {seed}: the gateway holds charges under unexpected keys (double charges?): {', '.join(stray[:3])}")
    for o in day["orders"]:
        charged = gw.records.get(f"charge-{o['id']}", 0)
        expect(charged == o["total"], f"day {seed}: order {o['id']} charged {charged}, total {o['total']}")
        expect(o["refunded"] <= charged, f"day {seed}: order {o['id']} refunded more than charged")
    net = sum(c for k, c in gw.records.items() if k.startswith("charge-")) - sum(c for k, c in gw.records.items() if k.startswith("refund-"))
    expect(day["balances"].get("cash", 0) == net, f"day {seed}: ledger cash {day['balances'].get('cash', 0)}, gateway {net}")
    expect(sum(day["balances"].values()) == 0, f"day {seed}: trial balance off by {sum(day['balances'].values())} cents")
    expect(all(day["balances"].values()), f"day {seed}: balances list accounts at 0")

seen = []
for line in problems:
    if line not in seen:
        seen.append(line)
if seen:
    print(f"The books don't balance ({len(seen)} problems):")
    for line in seen[:25]:
        print(" -", line)
    sys.exit(1)
print("Books balance: every order charged once, refunds within the charge, ledger matches the gateway.")
