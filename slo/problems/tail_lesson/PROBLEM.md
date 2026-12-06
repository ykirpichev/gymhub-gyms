# Lesson: the tail is what users feel

An SLO (service level objective) is a promise about a distribution, not an average: "99% of requests finish within
300 ms, measured over 5 minutes". This lesson gives you the four ideas every exercise in this gym leans on.

##### Percentiles, not means

Sort the latencies of N requests. The **p99** is the value below which 99% of them fall. With the *nearest-rank*
definition used in this gym, it is the value at position `ceil(0.99 × N)` in the sorted list (counting from 1). A mean
can look perfect while 2% of users wait ten times longer: a service with 98 requests at 10 ms and 2 at 2 s has a mean of
50 ms and a p99 of 2 s.

**Goodput** is the share of requests that succeeded *within the deadline*. A request answered after the client gave up
is work the server did for nobody.

##### Fan-out makes the tail common

A page that calls 100 backends is as slow as its slowest call. If each backend is slow 1% of the time,
independently, the page is fast only when all 100 are: `0.99^100 ≈ 0.37`. So 63% of pages hit someone's p99. That is why
large systems care about p99.9 of their leaves, and why tricks like *hedged requests* (send a second copy after the
p95 time, take whichever answers first) exist.

##### Little's law

In any stable system, the average number of requests inside it equals the arrival rate times the average time each
spends there: `L = λ × W`. 2,000 requests per second at 50 ms each means 100 requests in flight on average. It tells you
how many threads, connections or batch slots a service needs, and it works in reverse: if your queue holds 5,000
requests and you serve 1,000 per second, a new request waits about 5 s.

##### Utilization and waiting

A server that is busy a fraction `ρ` of the time makes requests wait more as `ρ` approaches 1. For the simplest model
(one server, random arrivals and service times, the M/M/1 queue) the mean time in the system is `S / (1 − ρ)` for a
service time `S`: at 50% busy a request takes 2S, at 90% it takes 10S, at 99% it takes 100S. Real services differ in the
constants, never in the shape: **the last 10% of capacity costs most of the latency**. And above 100% there is no
steady state at all: the queue grows for as long as the overload lasts, and every request that joins it waits longer
than the one before.

```mermaid
flowchart LR
  A[Arrivals λ] --> Q[Queue]
  Q --> S1[Worker]
  Q --> S2[Worker]
  Q --> S3[Worker]
  S1 --> D[Done]
  S2 --> D
  S3 --> D
```

##### How the exercises are graded

The coding exercises in this gym hand your policy to a **deterministic simulation**: requests arrive at random times
drawn from a seeded generator, wait in queues, take random service times, and sometimes get lost, all on a virtual
clock. The same seed always gives the same run, so when a seed fails, it fails the same way every time and you can
reason about it. The grader runs several seeds and reports goodput and p99 for each against the targets.
