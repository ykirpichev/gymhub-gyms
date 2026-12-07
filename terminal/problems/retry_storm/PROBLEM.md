# Stop the retry storm

Read `/app/INCIDENT.md`, then make `inference_client/retry.py` in `/app` follow the retry contract in
`/app/README.md`. `call_with_retries(send, request, *, budget, sleep, now, rng, policy)` must:

1. return a non-retryable response at once (anything but 429, 502, 503, 504; a 500 too);
2. retry only idempotent requests: GET, HEAD, PUT, DELETE, and POST only with an `Idempotency-Key`
   header (any case), and never change the request;
3. make at most `policy.max_attempts` attempts;
4. wait `Retry-After` seconds when a 429 or 503 says so (whole seconds only; give up when it is longer
   than `policy.max_retry_after`), else full jitter: `rng.uniform(0, min(cap, base * 2 ** (n - 1)))`
   before the n-th retry, one `rng.uniform` call per such wait;
5. give up rather than wait past `policy.deadline` from the first attempt;
6. spend the shared `RetryBudget` (`deposit()` once per call, `try_spend()` once per retry) and give up
   when it is empty.

Decide in the order the README gives. When you give up, return the last response, or raise the last
`ConnectionError`/`TimeoutError`. Use only the `sleep`, `now` and `rng` you are given. Hidden tests replay
hundreds of calls against a scripted gateway (outages, timeouts, `Retry-After`, slow replies) with fresh
random cases each time, and compare every send, wait and result with the contract.
