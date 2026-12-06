#### What the starter does
Before t = 20 s, waits are a few milliseconds and the 100 ms timeout only fires for lost responses. During the slowdown,
the queue grows (700 arriving, 500 served per second), waits pass 100 ms, and every attempt times out and is retried
three times: up to 2,800 attempts per second. The server keeps working through abandoned attempts. When its capacity
returns to 1,000 per second, the offered load is still near 2,800 because everything still times out. Goodput after
t = 45 s is zero: a metastable failure.

#### The fix
A **retry budget** makes the retry rate proportional to the success rate. When almost everything succeeds, the bucket
stays full and each lost response gets its retry. When most attempts fail, successes stop refilling the bucket, it runs
dry after ten retries, and the clients stop amplifying. **Jittered exponential backoff** keeps the retries that do
happen from arriving in a burst. The short 100 ms timeout is safe because the budget, not the timeout, decides how much
extra load a failure creates; it keeps the p99 low when a response is lost.

#### Why "retry once" is not enough
A policy that retries every failure exactly once still doubles the load while everything is failing: 1,400 attempts
per second against a capacity of 1,000 after the slowdown, so the queue never drains. Any fixed retry count has this
problem. Only a limit tied to the success rate removes it.

#### Pitfalls
- Spending tokens on the first attempt, so the budget throttles normal traffic.
- A timeout as long as the deadline: lost responses then miss the deadline even with a retry.
- Backoff without jitter: clients that failed together retry together.
