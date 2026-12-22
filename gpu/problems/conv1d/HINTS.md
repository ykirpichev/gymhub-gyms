# Hints for 1D convolution

Each `## Hint` section is revealed one at a time by `gpu-gym hint conv1d`.

## Hint 1

One thread per output: compute `i` from the block and thread index, return if `i >= out_n` where `out_n = N - K + 1`, then loop `k` from 0 to `K`, accumulate `A[i + k] * W[k]` into a local `float sum = 0.0f`, then write `C[i] = sum` once. Do not accumulate with `C[i] +=`: the output starts out filled with NaN.

## Hint 2

All threads read the same `W[k]` at the same time. Put `W` in `__constant__` memory, which broadcasts one address to a whole warp. Declare `__constant__ float Wc[64];` and copy into it in `solve` with `cudaMemcpyToSymbol(Wc, W, K * sizeof(float), 0, cudaMemcpyDeviceToDevice)`. Keep the plain-pointer path for `K` larger than the array.

## Hint 3

A block of `T` threads needs `T + K - 1` consecutive inputs. Load them into shared memory once, with coalesced reads, then `__syncthreads()` and compute every window from shared memory. The extra `K - 1` "halo" values need a second load by some threads. Guard the loads near the end of `A`. Bench it against your first version. The cache already serves repeated reads, so this can be slower.

## Hint 4

Have each thread compute 4 adjacent outputs, straight from global memory. Keep three inputs in registers. Each step over `k` loads one new input, adds to all four sums, and shifts the registers by one. Write the four results with one `float4` store, and use a quarter of the blocks in `solve`.
