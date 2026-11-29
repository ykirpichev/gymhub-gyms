# Hints for sort_pairs

Each `## Hint` section is revealed one at a time by `gpu-gym hint sort_pairs`.

## Hint 1

Structure `solve` as a loop over four passes (`shift = 0, 8, 16, 24`) that ping-pongs between two key buffers and two value buffers. Allocate one scratch pair with `cudaMalloc`; passes 1 and 3 write to the scratch pair, passes 2 and 4 write to the outputs, so the result ends up in `keys_out` and `values_out` with no final copy. The first pass reads the inputs directly.

## Hint 2

Per pass, compute a table `hist[block][digit]` (one row of 256 counts per block of, say, 256 keys) with a kernel that uses shared-memory atomics and then stores its row. Then you need `start[block][digit]` = (number of keys with a smaller digit anywhere) + (number of keys with this digit in earlier blocks). For a first version, compute that table on one GPU thread or even on the host: correctness first.

## Hint 3

In the scatter kernel, each thread needs its rank among the threads of its block with the same digit and a lower thread index. With the block's 256 digits in shared memory, the simplest correct way is a loop `for (int u = 0; u < threadIdx.x; u++) rank += (digit[u] == mine);`. It is O(block²) per block but entirely in shared memory, and it is stable by construction. Then write the key and the value to `start[block][mine] + rank`.

## Hint 4

To replace the quadratic rank: split the 8-bit pass into warp-level work. For each lane, `__match_any_sync(0xffffffff, digit)` gives the lanes of its warp with the same digit; `__popc(mask & ((1u << lane) - 1))` is the rank inside the warp. Add per-warp digit counts for the warps before it (a small shared table).

## Hint 5

Fewer sweeps: compute all four global histograms in a single kernel before the first pass. If one digit's histogram has a single non-zero bin, every key has the same digit there and the pass can be skipped (mind which buffer the result then ends up in).
