#### The idea
The naive kernel does one global `atomicAdd` per element. When many elements share a bin, those atomics collide and
serialize. Give each block a private histogram in shared memory (`bins <= 1024`, at most 4 KB), count into it with
fast shared atomics, then merge it into the global one with one atomic per non-empty bin.

#### A solution
```cuda
__global__ void hist_kernel(const float* A, float* counts, int N, int bins) {
    extern __shared__ unsigned int local[];
    for (int b = threadIdx.x; b < bins; b += blockDim.x) local[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        atomicAdd(&local[(int)A[i]], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < bins; b += blockDim.x)
        if (local[b]) atomicAdd(&counts[b], (float)local[b]);
}

extern "C" void solve(const float* A, float* counts, int N, int bins) {
    int threads = 256, sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaMemset(counts, 0, bins * sizeof(float));          // all-zero bits is 0.0f
    hist_kernel<<<4 * sms, threads, bins * sizeof(unsigned int)>>>(A, counts, N, bins);
    cudaDeviceSynchronize();
}
```

#### What it costs
`4N` bytes read; the rest is atomics. With a private histogram, global atomics drop from `N` to about
`blocks × bins`. Skewed data (everything in one bin) is the stress test: shared atomics still collide within a block,
and a further trick is one histogram per warp.

On a Jetson Orin, one global atomic per element takes about 29 ms, no faster than PyTorch. With a private histogram per block it
is 4.0 ms.

#### Pitfalls
- Forgetting to zero `counts` (it starts as NaN) or the shared histogram (shared memory is not initialized).
- Counting in `float` in shared memory works, but integer counters are exact by construction and faster.
- Launching one block per 256 elements: then each block merges a whole histogram for very little counting.

#### Follow-up answers

- **Why is a histogram of mostly-equal values much slower than one of uniform values?** Atomics on the same address are done one after another. With uniform values, the 32 lanes of a warp mostly hit different bins. With equal values they all hit one, so each instruction is split into 32 serialized updates.
- **Privatize the histogram per block in shared memory. When does it stop fitting?** Each resident block needs `bins × 4` bytes, and several blocks share an SM's shared memory. At 256 bins that is 1 KB and no concern. Above roughly 12,000 bins a single block's 48 KB default limit is used up; then sort first, or process the bins in ranges.
- **Are floating-point atomic sums deterministic? What about integer counts?** Floating-point sums are not: rounding depends on the order, and the order changes from run to run. Integer counts are exact in any order, so they are deterministic.
