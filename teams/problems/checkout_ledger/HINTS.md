## Hint 1 (lead)

Four parts, four files, four contracts. Two are small and exact (money, ledger): good work to hand an
agent with the docstring as its spec. Pricing is a close reading of POLICY.md and payments is reasoning
about failures: whoever reviews merges should read those two diffs line by line.

## Hint 2 (money)

`float("0.29") * 100` is 28.999999999999996. Parse the digits as text. For `allocate`, give everyone the
floor of their share, then hand out the leftover cents by largest remainder.

## Hint 3 (pricing)

Follow POLICY.md in order: 3 for 2, then the coupon on what is left (never on gift cards), then tax on
the net, per line. Python's `round()` on a float is not the policy's rounding: do it with integers.

## Hint 4 (payments)

A timeout does not mean the charge failed. Keep one key per charge, and after a timeout ask the gateway
(`lookup`) before you try again. A fresh key per retry is exactly how customers get charged twice.

## Hint 5 (ledger)

`int(goods * share)` drops fractions of cents on every refund, and they add up. Split the refund by largest
remainder (the rule `money.allocate` uses) so the postings sum to 0 exactly.
