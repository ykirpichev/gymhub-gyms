## Hint 1

Admit everything, and see what the grader reports: during overload, how long does a request wait in the queue? Is any
of the work the server does useful?

## Hint 2

A bound on the queue's length helps in the first window. Does the same bound work when the service is twice as slow
again? What does a queue of 40 requests cost at 200 per second?

## Hint 3

Measure what you care about: in `on_dequeue`, `now - enqueued_at` is the time that request waited. Keep a moving
average and reject arrivals while it is above a target of a few tens of milliseconds.

## Hint 4

If you reject based on recent waits only, make sure you still admit something (for example while the queue is
nearly empty), or the measurement never updates again.
