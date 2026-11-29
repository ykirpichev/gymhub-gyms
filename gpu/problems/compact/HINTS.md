# Hints for compact

Each `## Hint` section is revealed one at a time by `gpu-gym hint compact`.

## Hint 1

Plan three kernels and two scratch arrays of one `int` per block (`cudaMalloc` them in `solve`): `count_kernel` writes each block's number of kept elements, a scan turns the counts into offsets, and `scatter_kernel` writes the kept elements. For a first version the scan can even run on one thread, or on the host after a `cudaMemcpy`: get it correct, then make it fast.

## Hint 2

In `count_kernel`, with 256 threads per block and one element per thread: `unsigned m = __ballot_sync(0xffffffff, i < N && X[i] > 0.0f);`. Lane 0 of each warp writes `__popc(m)` to a shared array, and after `__syncthreads()` one thread adds the 8 values and stores the block's count. Every lane must execute the ballot, so compute the predicate first and never put the ballot inside an `if`.

## Hint 3

In `scatter_kernel`, compute the same ballot. Lane 0 of each warp writes `__popc(m)` to `warp_count[warp]`; after `__syncthreads()` each thread computes `warp_base` as the sum of `warp_count[0 .. warp-1]` (at most 7 additions). A kept element goes to `Y[block_offset[b] + warp_base + __popc(m & ((1u << lane) - 1))]`.

## Hint 4

`count[0]` is the last block's offset plus the last block's count. The tail of `Y` still has to be zeroed: launch one more kernel that writes zeros from `count[0]` to `N`, or zero all of `Y` first with `cudaMemset` (simpler, but an extra pass over memory).

## Hint 5

To go faster, let each thread handle several elements (say 4 or 8 per thread, so 1024 to 2048 per block): fewer blocks, a shorter scan, and more loads in flight per warp. Each thread then keeps a small local count and the ballot trick is applied once per element slot.
