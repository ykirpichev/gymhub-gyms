# Incident: the books don't balance

Last week's checkout double-charged customers when the payment gateway timed out, charged coupons on
gift cards, put the wrong tax on half the orders, and finance's trial balance is off by a few cents
every day. Four modules, four owners:

| Part | File | Symptom | Kind of work |
|---|---|---|---|
| `money` | `shop/money.py` | `"1,234.50"` crashes, `0.29` becomes 28 cents, splits lose cents | small, exact, well specified |
| `pricing` | `shop/pricing.py` | totals disagree with finance's policy | read `POLICY.md` closely: the policy is the spec |
| `payments` | `shop/payments.py` | timeouts lead to double charges; refunds can exceed the charge | reason about failures |
| `ledger` | `shop/ledger.py` | refunds post fractions of cents away; the trial balance drifts | small, exact; same split rule as `money.allocate` |

`shop/checkout.py` (the flow) and `shop/gateway.py` (the gateway's interface and a flaky fake) are shared,
nobody owns them, and the fix is not in them: the hidden check replays other days with its own copies
and its own, differently flaky, gateway.

Each module's docstring is its contract (for pricing, together with `POLICY.md`). The hidden check scores
every part on its own, through that contract, and then replays whole days: every order priced by the
policy, charged exactly once, refunds never over the charge, and the ledger balancing to the cent with the
gateway. A part is worth 0.2; the whole day is the last 0.2.

Working as a team of people and agents: the exact, well-specified parts suit an agent; the policy and
the failure reasoning reward a careful reader, and so does reviewing every merge. Keep to your own file,
merge often, and run `python3 loadtest.py` on the merged tree before you call it done.
