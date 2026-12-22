# Hints for decode_attention

Each `## Hint` section is revealed one at a time by `gpu-gym hint decode_attention`.

## Hint 1

Start with one warp per conversation and the loop from `attention`. The only change is that `j` runs to `length[b]`, and that `K` and `V` start at `b * L * d`.

## Hint 2

Now use one block of 8 warps per conversation. Warp `w` takes keys `w`, `w + 8`, `w + 16`, and so on. Each warp has its own `m`, `l` and `acc`.

## Hint 3

To merge, every warp writes its `m`, `l` and `acc` to shared memory. After `__syncthreads()`, let one thread per output column find the largest `m`, and add up `l[w] * expf(m[w] - top)` and `acc[w][c] * expf(m[w] - top)`.

## Hint 4

If you get NaN for short conversations, look at a warp without keys. `expf(m - m_new)` with both at `-INFINITY` is NaN, but that only happens if you update without a key.
