# inference_client: the retry contract

`call_with_retries(send, request, *, budget, sleep, now, rng, policy=Policy())` sends `request` with
`send(request)` and retries per this contract. It returns the final `Response`, or raises the final
exception.

- `request` is a dict: `{"method": "GET", "path": "/v1/models", "headers": {...}}`. Never change it.
- `send(request)` returns a `Response` (`status`, `headers`) or raises `ConnectionError` or
  `TimeoutError`. Any other exception propagates at once.
- `sleep(seconds)` waits, `now()` is a monotonic clock in seconds, `rng.uniform(a, b)` is the random
  source: use these, never `time` or `random` directly.
- `budget` is the process-wide `RetryBudget` (budget.py).

After each attempt, decide in this order:

1. **Done?** A response whose status is not 429, 502, 503 or 504 is returned as it is (including 500).
2. **Safe to retry?** GET, HEAD, PUT and DELETE are idempotent. POST is retried only when the request
   has an `Idempotency-Key` header (any case). Otherwise give up.
3. **Attempts left?** At most `policy.max_attempts` attempts in total (the first one counts).
4. **Delay.** For a 429 or 503 whose `Retry-After` header (any case) is a whole number of seconds
   (digits only), the delay is that number; if it is larger than `policy.max_retry_after`, give up.
   Otherwise the delay is full jitter: `rng.uniform(0, min(policy.cap, policy.base * 2 ** (n - 1)))`
   for the n-th retry (n = 1 for the first retry). Call `rng.uniform` exactly once per such delay and
   never otherwise.
5. **Deadline.** Give up if `now() + delay` would be later than the time of the first attempt plus
   `policy.deadline`.
6. **Budget.** Give up if `budget.try_spend()` returns False.
7. `sleep(delay)`, then attempt again.

Call `budget.deposit()` once per call, before the first attempt. "Give up" means: return the last
response, or raise the last exception if the last attempt raised.
