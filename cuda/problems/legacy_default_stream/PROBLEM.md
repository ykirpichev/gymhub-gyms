# The legacy default stream

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Simulate how the legacy default stream orders work. `ops` is a list of `[stream, duration]` in the order the host
enqueues them; enqueuing takes no time and everything is enqueued at time 0. The GPU can run any number of operations
at once, subject to these rules:

1. An operation starts after the previous operation of its own stream has finished.
2. An operation on stream 0 (the legacy default stream) starts after **every** operation enqueued before it has
   finished.
3. An operation on any stream starts after the last stream-0 operation enqueued before it has finished.

Each operation starts as early as the rules allow. Return the list of finish times.

Example: `solve([[1, 4], [2, 6], [0, 2], [1, 3], [2, 1]])` → `[4, 6, 8, 11, 9]`. The two first operations overlap; the
stream-0 operation waits for both (start 6, end 8); the last two wait for it.
