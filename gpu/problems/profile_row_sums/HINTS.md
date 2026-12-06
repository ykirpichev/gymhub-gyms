# Hints for profile and fix: row sums

Each `## Hint` section is revealed one at a time by `gpu-gym hint profile_row_sums`.

## Hint 1

Start with the launch, not the loop. The benchmark has 1024 rows and the starter gives each row one thread, so the grid is 4 blocks of 256 threads: 32 warps for the whole GPU. A GPU hides memory latency by switching between many warps on each SM. With one or zero blocks per SM there is nothing to switch to, which is why the profiler shows low achieved occupancy and neither the SMs nor memory busy.

## Hint 2

Now the loop. At iteration `c`, thread `r` reads `X[r * cols + c]`. Neighbouring threads are `cols * 4 = 131072` bytes apart, so one warp-wide load touches 32 different 32-byte sectors and uses 4 bytes of each. Make neighbouring threads read neighbouring addresses instead: give each row a whole block, and let thread `t` read columns `t, t + blockDim.x, t + 2 * blockDim.x, ...`.

## Hint 3

One block per row (`grid = rows`, `block = 256`, `row = blockIdx.x`) leaves each thread holding a partial sum. Combine them: a warp shuffle (`__shfl_down_sync(0xffffffff, v, offset)` for offsets 16, 8, 4, 2, 1), then one value per warp in `__shared__ float part[32]`, then the first warp adds those up and thread 0 writes `out[row]`.

## Hint 4

If you are close to the target but not under it, load four floats at a time. When `cols % 4 == 0`, every row starts on a 16-byte boundary, so you can read the row as `const float4*` and add `v.x + v.y + v.z + v.w`. Keep the plain loop for other widths, or handle the tail separately.
