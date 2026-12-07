# Incident 3107: retry storm took the inference gateway down for 40 minutes

At 14:02 one gateway replica restarted. Its neighbours answered `503 Retry-After: 2` for a few seconds,
as designed. Every client retried at once, every 100 ms, ignoring `Retry-After`, and kept going after
their 10 s request deadline. The extra load kept the gateway at 503 for 40 minutes.

Two more findings from the review:

- `POST /v1/completions` was retried after timeouts. Without an `Idempotency-Key` the gateway cannot
  tell a retry from a new request, so 1,800 users were billed twice for the same completion.
- A `500` (the model server threw) was retried 5 times. It never helps, and it multiplied the cost of a
  bad prompt by 6.

The platform team wrote down the retry contract the client must follow (README.md). The current
`inference_client/retry.py` predates it. `budget.py` is correct and already shared by every call in a
process, but `retry.py` never uses it.
