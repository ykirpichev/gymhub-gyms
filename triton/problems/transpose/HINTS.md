# Hints for matrix transpose

Each `## Hint` section is revealed one at a time by `gpu-gym hint transpose`.

## Hint 1

Triton: build 2D offsets from `offs_m[:, None]` and `offs_n[None, :]`, load a `BLOCK_M × BLOCK_N` tile of `A` with a mask, and store it to `C` using `offs_n[None, :] * M + offs_m[:, None]` as the address. Triton reorders the tile through shared memory for you.

## Hint 2

The mask is `(offs_m[:, None] < M) & (offs_n[None, :] < N)`, the same for the load and the store.

## Hint 3

Try square tiles of 32 or 64 and `num_warps` 4 or 8; measure the GB/s against the copy peak.
