## Hint 1

Keep three pieces of state: the waiting queue (a deque), the running requests in admission order, and
the blocks each running request holds. Count blocks with `-(-tokens // block_size)`: `tokens // block_size`
undercounts the last, partly filled block, which is exactly the "KV cache block allocation failed" crash.

## Hint 2

In decode, a request needs a new block only when its token count after this step crosses a block
boundary. While it does not fit, preempt `running[-1]` (the newest admission) with `appendleft` on the
queue. If that was the request you were decoding, stop the decode phase.

## Hint 3

Prefill is plain FIFO: look only at `waiting[0]`, and `break` at the first request that does not fit.
Choosing the shortest prompt that fits gives better throughput in a benchmark and starves long prompts in
production. Skip prefill entirely in a step that preempted anything, or the request you just evicted is
admitted again in the same step.
