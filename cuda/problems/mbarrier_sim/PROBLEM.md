# Simulate an mbarrier

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Simulate one mbarrier. It starts in phase 0 with `count` pending arrivals and 0 pending bytes. `events` is a list of:

- `["arrive"]`: pending arrivals go down by 1.
- `["expect", n]`: pending bytes go up by `n` (a thread announces a TMA copy of `n` bytes).
- `["complete", n]`: pending bytes go down by `n` (the hardware delivered `n` bytes).
- `["wait", parity]`: a thread tests the barrier. The result is `True` if the phase with that parity (0 or 1) has
  completed, that is, if the current phase number has the other parity.

After an `arrive` or a `complete`, if pending arrivals and pending bytes are both 0, the phase completes: the phase
number goes up by 1 and pending arrivals are reset to `count`.

Return `[results, phase]`: the list of results of the `wait` events in order, and the final phase number. The events
never deliver more bytes than were announced, and never arrive more often than `count` per phase.

Example: `solve(1, [["expect", 4096], ["arrive"], ["wait", 0], ["complete", 2048], ["wait", 0], ["complete", 2048], ["wait", 0]])`
→ `[[False, False, True], 1]`: the arrival alone does not complete the phase; the last byte does.
