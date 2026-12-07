## Hint 1

First find out what the starter does wrong: look at `amplification` and at goodput after t = 45 s. The service's
capacity came back at t = 30 s. Why didn't the system?

## Hint 2

No retries at all keeps the system alive, but 2% of responses are lost: about 98% goodput, short of 99.5%. You need
retries that stop by themselves when most attempts are failing.

## Hint 3

A token bucket: start with some tokens, add 0.1 per success (up to a cap), spend 1 per retry, give up when it is empty.

## Hint 4

Lost responses cost you a whole timeout. Normal requests finish in tens of milliseconds, so the timeout can be much
shorter than the deadline without turning healthy requests into retries.
