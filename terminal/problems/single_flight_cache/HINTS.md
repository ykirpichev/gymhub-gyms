## Hint 1

The check `if key in self._values` and the store after `loader()` are far apart; every thread that
arrives in between loads again. One lock around the whole method fixes that but serializes every key.

## Hint 2

Keep a small lock only for the dictionaries, and never hold it while `loader` runs. Record "key K is
being loaded" (for example with a `threading.Event`, or a `concurrent.futures.Future`) so later
threads know to wait instead of loading.

## Hint 3

When the load fails, store the exception for the waiters, wake them, and remove the in-flight
record so the next call starts a new load.
