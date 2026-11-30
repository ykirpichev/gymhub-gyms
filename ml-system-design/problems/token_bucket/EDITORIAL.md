#### Approach

Refill lazily: the bucket's level is only computed when a request arrives, from the time since the last one. That
makes the limiter `O(1)` per request with two numbers of state per key, which is why it is the standard choice.

#### Two limits in one

`capacity` bounds the **burst** (how much can be spent at once after a quiet period); `rate` bounds the **long-run**
throughput. A tenant can never exceed `capacity + rate × T` in any window of `T` seconds.

#### For LLM traffic

Charge prompt tokens on admission and reserve an estimate of output tokens (the request's `max_tokens`, or a typical
value), then settle the difference when the response finishes. Across many gateway instances, keep the buckets in a
shared store (one atomic script per request) or give each instance a share of the rate and rebalance periodically.
