# Shed load at the server

This time the clients are well behaved and you own the **server**. Write its admission policy.

#### The system

- Requests arrive at random at **700 per second** for **60 s**, each with a **1 s deadline**.
- The server runs **10 requests at a time** from a FIFO queue; a request takes an exponentially distributed time with a
  mean of **10 ms** (capacity 1,000 per second). From **t = 10 s to 25 s** it is **2.5x slower** (capacity 400 per
  second), and from **t = 25 s to 40 s** it is **5x slower** (capacity 200 per second). Then it recovers.
- Clients wait **500 ms** per attempt and retry at most twice, with jittered backoff, from a retry budget (the policy
  from the previous exercise, with a 500 ms timeout). A rejection reaches the client in 0.5 ms and counts as a failed
  attempt.
- Nothing is lost on the network.

#### Your class

```python
class Admission:
    def __init__(self): ...
    def on_arrival(self, now, queue_length, busy): ...       # True: join the queue. False: reject now
    def on_dequeue(self, now, enqueued_at, deadline): ...    # True: run it. False: drop it (the client gets a rejection)
```

`on_arrival` is called for every attempt as it arrives, with the number of requests waiting in the queue and how many of
the 10 workers are busy. `on_dequeue` is called when a worker takes the request at the head of the queue: `enqueued_at`
is when it joined the queue and `deadline` is the absolute time its request expires (its first attempt plus 1 s). Times
are simulated seconds.

#### The targets, on each of three seeds

| Window | Requests that succeed within 1 s | p99 latency of those |
|---|---|---|
| 2.5x slower, t = 12-25 s | at least 50% | at most 300 ms |
| 5x slower, t = 27-40 s | at least 24% | at most 450 ms |
| recovered, t = 45-60 s | at least 99% | at most 100 ms |

The capacity is 57% of the demand in the first window and 29% in the second, so those targets mean using most of the
capacity for requests that still finish in time. The starter admits everything.
