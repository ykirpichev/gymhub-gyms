# Quantize a block to FP4

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Quantize one block of numbers to block-scaled FP4 and return what the hardware would read back. FP4 E2M1 has the
magnitudes `GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 6]` and a sign.

Let `amax` be the largest absolute value in `block`. The block's scale depends on `scheme`:

- `"nvfp4"`: `scale = amax / 6` (real NVFP4 also rounds the scale to FP8; ignore that here).
- `"mxfp4"`: `scale = 2 ** (e - 2)`, where `2 ** e` is the largest power of two that is `≤ amax` (`e` may be negative).

If `amax` is 0, the scale is 1. Each value `x` becomes `sign(x) × g × scale`, where `g` is the entry of `GRID` nearest
to `|x| / scale`. A value exactly halfway between two entries goes to the one with the **even index** in `GRID`;
`|x| / scale` above 6 saturates to 6.

Return `[scale, values]`.

Example: `solve([10, 3, 1.2, -0.3], "nvfp4")` → scale 1.6667, values `[10, 3.3333, 0.8333, 0]` (the scaled inputs
6, 1.8, 0.72, −0.18 round to 6, 2, 0.5, 0). `solve([10, 3, 1.2, -0.3], "mxfp4")` → scale 2, values `[8, 3, 1, 0]`: the
scaled 10 is 5, halfway between 4 and 6, and goes to 4 (index 6).
