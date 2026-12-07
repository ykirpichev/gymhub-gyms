# Busy time and gaps from a timeline

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

A timeline export gives every piece of GPU work (kernels and copies, on any stream) as `[start, end]` in nanoseconds,
with `end > start`. Work on different streams can overlap, and the list is in no particular order.

Over the window from the earliest `start` to the latest `end`, return `[busy, idle, longest_gap]`:

- `busy`: the time during which **at least one** interval is running (overlaps count once),
- `idle`: the rest of the window,
- `longest_gap`: the longest stretch inside the window with nothing running (0 if there is none).

Return `[0, 0, 0]` for an empty list.

Example: `solve([[0, 10], [5, 20], [30, 40]])` → `[30, 10, 10]`: the GPU runs from 0 to 20 and from 30 to 40, in a
window of 40.

This is the computation behind a timeline's "GPU utilization" row, and the longest gap is often where to look first.
