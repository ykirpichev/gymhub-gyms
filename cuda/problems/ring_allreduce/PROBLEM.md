# Ring all-reduce

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Simulate a ring all-reduce. There are `P` GPUs, and `data[g]` is GPU `g`'s vector, already cut into `P` chunks (one
number per chunk). GPU `g` always sends to GPU `(g + 1) % P`. In every step all GPUs send at the same time, using the
values from before the step.

- **Reduce-scatter**, steps `s = 0 … P − 2`: GPU `g` sends its current value of chunk `(g − s) % P`; the receiver
  **adds** it to its own value of that chunk.
- **All-gather**, steps `s = 0 … P − 2`: GPU `g` sends its current value of chunk `(g + 1 − s) % P`; the receiver
  **replaces** its own value of that chunk.

Return `[after_reduce_scatter, after_all_gather]`: the `P` vectors after each phase.

Example: `solve([[1, 2], [10, 20]])` → `[[[1, 22], [11, 20]], [[11, 22], [11, 22]]]`. In the single reduce-scatter
step GPU 0 sends chunk 0 (1) and GPU 1 sends chunk 1 (20); then each GPU forwards its complete chunk.
