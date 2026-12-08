# Retry policy (gateway team, v2)

The contract for `gw/retry.py`. Retries hide a replica's bad minute from users; uncontrolled retries
turn a bad minute into an outage (every client tripling its load on a fleet that is already down). These
rules are what we agreed with the serving and product teams after the last retry storm.

## The budget

`Budget(capacity, per_request, retry_cost)` is one shared bucket for the whole gateway. It starts full
(`capacity`). Every new request (not a retry) deposits `per_request`, up to `capacity`. A retry that
pays costs `retry_cost`. With the defaults (50, 1, 10) retries stay near 10% of traffic, with a burst of 5.

- `deposit()`: one new request.
- `spend(cost) -> bool`: take `cost` if the bucket holds at least that much (True), else take nothing (False).
- `level() -> int`.

## The decision: `decide(request, error, now, budget) -> {"retry": False}` or `{"retry": True, "at": tick, "paid": bool}`

`request`: `{"id", "tier" ("interactive" | "batch"), "attempts" (made so far, including the one that just
failed), "deadline", "streamed" (tokens already sent to the client), "idempotent", "free_retries_used"}`.
`error`: `{"kind", "retry_after" (ticks or None), "replica"}`. Check the rules in this order; the first
that says no is the answer.

1. **Never after output.** If any token was streamed to the client (`streamed > 0`), do not retry: the
   client already shows a partial answer, and a retry would show a different one.
2. **Only retryable errors.** `unavailable` and `overloaded`: yes. `timeout`: yes (nothing was streamed,
   by rule 1). `internal`: only if the request is `idempotent`. Anything else (`bad_request`,
   `too_large`, unknown kinds): no.
3. **At most 3 attempts.** If `attempts >= 3`: no.
4. **When.** Wait `2 * 2 ** (attempts - 1)` ticks (2, then 4). If the error has a `retry_after`, wait at
   least that long (`max` of the two). The retry is at `now + wait`.
5. **Not into the deadline.** If `now + wait >= deadline`: no.
6. **Pay.** An interactive request's first retry is free (a person is waiting; `free_retries_used == 0`),
   and does not touch the budget: `{"retry": True, "at": ..., "paid": False}`. Every other retry must
   `spend(retry_cost)`; if the budget cannot pay: no. Otherwise `{"retry": True, "at": ..., "paid": True}`.

`decide` changes nothing but the budget (and only in rule 6). The gateway sends a retry to a replica it
has not tried for this request when it can; that is not `decide`'s job.

## Worked examples

Budget (50, 1, 10) at level 12; `now` = 100.

- Batch, attempts 1, deadline 200, streamed 0, error `unavailable`: wait 2, pay 10 ->
  `{"retry": True, "at": 102, "paid": True}`, budget 2.
- Then the same for another batch request: the budget holds 2 < 10 -> `{"retry": False}`.
- Interactive, attempts 1, free_retries_used 0, error `overloaded` with retry_after 7: wait max(2, 7) = 7
  -> `{"retry": True, "at": 107, "paid": False}`; the budget is untouched.
- Interactive, attempts 2, streamed 3, error `timeout`: rule 1 -> `{"retry": False}`.
- Batch, attempts 2, deadline 103, error `unavailable`: wait 4, 104 >= 103 -> `{"retry": False}`.
