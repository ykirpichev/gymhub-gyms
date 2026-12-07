# Where an accumulator element lives

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

`mma.sync.aligned.m16n8k16` leaves a 16 × 8 accumulator tile spread over the 32 lanes of a warp, four floats
`c[0] … c[3]` per lane. The PTX manual defines the layout:

```
row = lane // 4 + (0 if i < 2 else 8)
col = (lane % 4) * 2 + (i % 2)
```

To rescale one **row** of the tile in registers (as flash attention must), you need the inverse map. Implement
`solve(row, col)`:

- with `0 <= col < 8`, return `[lane, i]` for the element at that row and column;
- with `col = -1`, return the sorted list of the `[lane, i]` pairs that hold the 8 elements of the row.

Example: `solve(0, 0)` → `[0, 0]`; `solve(9, 5)` → `[6, 3]`; `solve(8, -1)` →
`[[0, 2], [0, 3], [1, 2], [1, 3], [2, 2], [2, 3], [3, 2], [3, 3]]`.
