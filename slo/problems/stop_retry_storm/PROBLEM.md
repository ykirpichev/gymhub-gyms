# Stop the retry storm

You own the **client library** that every caller of a service uses. Write its retry policy.

#### The system

- Requests arrive at random at **700 per second** for **60 s**.
- The service runs **10 requests at a time** from a FIFO queue. Each takes an exponentially distributed time with a mean
  of **10 ms** (capacity 1,000 per second). From **t = 20 s to t = 30 s** it is **2x slower** (capacity 500 per second).
- **2% of responses are lost** at random: the server did the work, but the client never hears back and only its timeout
  fires.
- Every request has a **1 s deadline** from its first attempt. An answer after it is a failure, and no attempt starts
  after it.
- The server always completes requests it has started or queued, even after the client gave up on them.

#### Your class

```python
class RetryPolicy:
    def __init__(self, rng): ...                # rng: a seeded random.Random for jitter
    def timeout(self, attempt): ...             # seconds to wait for attempt 0, 1, 2, ...
    def on_success(self, now): ...              # an attempt got its answer in time
    def on_failure(self, now): ...              # an attempt timed out
    def next_retry(self, now, attempt): ...     # delay in seconds before attempt `attempt` (1, 2, ...), or None to give up
```

One `RetryPolicy` object serves all requests of a run, so it can keep shared state such as a budget. `now` is the
simulated time in seconds. An attempt's timeout is cut short at the deadline.

#### The targets, on each of three seeds

- **Recovery:** of the requests that arrive between t = 45 s and t = 60 s, at least **99.5%** succeed within the
  deadline, and their **p99 latency is at most 400 ms**.
- **Amplification:** at most **1.10 attempts per request** over the whole run.

The starter retries every failure 3 times immediately with a 100 ms timeout. It does fine before t = 20 s. Run it and
read what happens after the slowdown ends.

#### What the grader reports

For each seed: `recovered_goodput`, `recovered_p99_ms`, `amplification` (attempts per request) and `overall_goodput`
(not graded, but worth watching). Retrying lost responses is what gets you from 98% to 99.5%; how you retry decides
whether the slowdown turns into an outage.
