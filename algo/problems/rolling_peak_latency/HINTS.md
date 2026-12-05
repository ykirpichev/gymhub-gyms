# Hints for Rolling peak latency

## Hint 1

When a new sample arrives with latency `x`, every older sample in the window with latency `<= x` is useless from now on. Why?

## Hint 2

Keep a deque of indices whose latencies strictly decrease from front to back. On arrival, pop from the back while the back's latency is `<= x`, then push the new index. The front is the window's maximum.

## Hint 3

Before reading the front, pop from the front while `times[front] <= times[i] - window`: those samples have left the window. Each index is pushed once and popped at most once, so the whole pass is `O(n)`.
