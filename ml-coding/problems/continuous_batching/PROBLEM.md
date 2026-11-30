# Continuous batching

Simulate an iteration-level scheduler with `slots` sequence slots. Each request is `[arrival, steps]`: it arrives at
step `arrival` and needs `steps ≥ 1` decode steps. At each step `t = 0, 1, 2, …`:

1. waiting requests that have arrived (`arrival ≤ t`) join free slots in order of arrival, ties by index;
2. every running request performs one step;
3. a request that has performed all its steps leaves; its finish time is `t + 1`, and its slot is free from the next
   step.

Return the finish times, in the order of the requests.
