# Lesson: retry storms and metastable failures

Retries feel free: a request failed, try again. During an outage they are the most expensive thing a client can do.

##### Retries multiply load exactly when there is no spare capacity

A server that can handle 1,000 requests per second receives 700. A slowdown halves its capacity to 500 for ten
seconds. A queue builds, waits grow, and clients with a 100 ms timeout start giving up and retrying. But the server
does not know the client gave up: it still runs the abandoned request when its turn comes. With 3 immediate retries,
every request can become 4 attempts, 2,800 per second against a capacity of 500.

Then the slowdown ends, and **nothing improves**. The queue is so long that every request waits past its timeout, so
every request is retried, so the load stays at 2,800 against a capacity of 1,000, so the queue stays long. The system
has two stable states, healthy and collapsed, and the trigger that moved it from one to the other is gone. This is a
**metastable failure**, and it is how many real outages last hours after their cause.

```mermaid
flowchart LR
  A[Slowdown] --> B[Longer queue]
  B --> C[Timeouts]
  C --> D[Retries]
  D --> E[More load]
  E --> B
```

##### Client side: spend retries from a budget

- **A retry budget** caps retries at a fraction of successful traffic: for example, a token bucket that gains 0.1 token
  per success and spends 1 per retry, so retries can never exceed about 10% of the load. When everything is failing,
  the budget runs dry and clients stop adding load.
- **Backoff with jitter** spreads retries out in time (`uniform(0, base × 2^attempt)`) instead of sending them all at
  once.
- **Fewer layers retrying.** If three layers each make up to 4 attempts, one user request can become `4^3 = 64` calls at
  the bottom. Retry at one layer.
- **A timeout that matches the latency you expect.** Too short, and normal slow requests become retries; too long, and a
  lost response costs the user the whole deadline.

##### Server side: say no early

A server that accepts everything during overload serves requests whose clients have already given up, and the useful
work drops to zero. It should keep the queue short and reject the excess **quickly**, so clients get a fast failure
instead of a slow one:

- **Bound the queue**, by length or better by expected waiting time: a length limit means a different wait when the
  service slows down.
- **Shed on queueing delay.** Track how long requests waited before being served. When they wait longer than a target,
  reject new arrivals (this is the idea behind CoDel).
- **Drop work that is already late.** Propagate the client's deadline and skip a request at dequeue when it can no longer
  finish in time.
- Watch for **self-locking rules**: "reject when recent waits are high" needs a way to see waits go down again once it
  rejects everything, or it never admits anything again.

##### The simulation in the next exercises

Requests arrive at random (a Poisson process) at 700 per second. One service runs 10 requests at a time (FIFO queue in
front), each taking an exponentially distributed time with a mean of 10 ms, so its capacity is 1,000 per second; a
*slowdown* multiplies that mean. Every request has a **1 s deadline** from its first attempt: a response after it is a
failure. The server always finishes what it starts, even for clients who gave up. You will write the client's retry
policy in one exercise and the server's admission policy in the other.
