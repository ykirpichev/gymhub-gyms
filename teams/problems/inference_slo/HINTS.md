## Hint 1 (lead)

The four parts are independent: each has its own file, contract and checks. Give each one an owner,
and keep `loadtest.py` as the team's integration test. Merge each fix as soon as its own checks pass.

## Hint 2 (scheduler)

Sorting by prompt length is "shortest job first": great for the median, and under load a long request
can be overtaken forever. The contract says arrival order and no overtaking. Remember a preempted
request comes back with its old arrival time.

## Hint 3 (kv_cache)

A request with 17 tokens and 16-token blocks holds two blocks. And `grow` adds blocks that `release`
must give back too.

## Hint 4 (metrics)

You cannot average percentiles. With one histogram per worker, add the bucket counts first, then take
the 99th percentile of the merged histogram.

## Hint 5 (admission)

A request whose prompt plus output can never fit in the whole cache would wait forever at the head of a
first-come-first-served queue. Shed it at the door, and shed when the queue is full.
