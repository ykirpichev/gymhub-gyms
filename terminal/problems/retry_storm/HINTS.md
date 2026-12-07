## Hint 1

Write the loop as the README's seven steps, in that order, each one a `break` (give up) or a fall
through. Most bugs here are a step done in the wrong order: for example checking the deadline before
you know the delay, or spending budget for a retry you then don't make.

## Hint 2

Keep the last response and the last exception separately. "Give up" returns the response, or raises the
exception if the last attempt raised. Catch only `ConnectionError` and `TimeoutError`: anything else is
a bug in the caller and must propagate.

## Hint 3

Header names are case-insensitive, and `Retry-After` can be an HTTP date or `1.5`: only whole seconds
(`"2".isdigit()`) count; anything else falls back to jitter. `rng.uniform` is called only for jitter, so a
wait from `Retry-After` must not consume a random number.
