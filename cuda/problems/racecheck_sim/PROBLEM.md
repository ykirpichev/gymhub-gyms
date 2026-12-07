# Find the shared-memory hazards

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Write the core of a race checker. `trace` is the list of events of one block, in the order they happened. An event is
one of:

- `["r", thread, addr]`: `thread` read shared-memory location `addr`
- `["w", thread, addr]`: `thread` wrote it
- `["sync"]`: a `__syncthreads()` completed (all threads passed the barrier)

Barriers split the trace into **epochs**, numbered from 0. Within one epoch the order of events from different threads
is an accident of scheduling, so a location has a hazard in an epoch when two **different** threads access it and at
least one of the accesses is a write:

- `"write-write"` if at least two different threads write it in that epoch;
- otherwise `"read-write"` if one thread writes it and some other thread reads it.

Return the list of `[epoch, addr, kind]`, sorted by epoch and then by address. A location with both kinds of conflict
in one epoch is reported once, as `"write-write"`.

Example: thread 0 writes location 5, thread 1 reads location 5, barrier, thread 1 reads location 5:
`solve([["w", 0, 5], ["r", 1, 5], ["sync"], ["r", 1, 5]])` → `[[0, 5, "read-write"]]`.
