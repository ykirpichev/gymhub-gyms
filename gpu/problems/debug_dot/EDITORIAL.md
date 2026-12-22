#### The idea
All four bugs are about shared state: memory that nobody initialized, a value read before it was written, and an update that
two threads make at once. The arithmetic is fine.

#### The fixed kernel
```cuda
__device__ float warp_sum(float v) {              // lane 0 ends up with the warp's total
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void dot_kernel(const float* A, const float* B, float* out, int N) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        sum += A[i] * B[i];
    }

    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();                                    // 1. wait until every warp has written its part
    if (warp == 0) {
        sum = lane < blockDim.x / 32 ? part[lane] : 0.0f;  // 2. only 8 of the 32 entries were written
        sum = warp_sum(sum);
        if (lane == 0) atomicAdd(out, sum);                 // 3. blocks update out at the same time
    }
}

extern "C" void solve(const float* A, const float* B, float* out, int N) {
    int threads = 256;
    int blocks = min((N + threads - 1) / threads, 64);
    cudaMemset(out, 0, sizeof(float));                  // 4. out holds garbage before the call
    dot_kernel<<<blocks, threads>>>(A, B, out, N);
    cudaDeviceSynchronize();
}
```

#### What each bug does

| Bug | What you see | Why |
|---|---|---|
| `out` is never set to 0 | every case is wrong, usually NaN | `+=` adds to whatever was in memory |
| lanes 8 to 31 read `part` entries that no warp wrote | wrong, or right by luck when they happen to hold 0 | shared memory is not initialized |
| no `__syncthreads()` between the write and the read of `part` | too small a sum, most often when warps have different amounts of work | warp 0 reads before the others have written |
| `out[0] += sum` from several blocks | right with one block, too small with more | a load, an add and a store: two blocks load the same old value and one update is lost |

#### What it costs
8 bytes read per element for 2 FLOPs: memory-bound. The fixes cost nothing you can measure: one barrier and one atomic per
block, and there are at most 64 blocks.

#### Pitfalls
- Stopping when the tests pass. The missing barrier and the uninitialized entries can both pass on one GPU and fail on another.
- Zeroing `out` inside the kernel from one block: the other blocks may already have added to it. Zero it before the launch.
- Replacing the atomic by "only block 0 writes": the other blocks' sums are then lost.

#### Follow-up answers

- **Two runs of a kernel give different answers. What do you check, in what order?** First whether the difference is only in the last digits: floating-point sums through atomics do that and it is not a bug. Then uninitialized memory, then unsynchronized shared memory, then plain updates of global addresses that several threads can reach.
- **Which of these four bugs could a test suite miss, and how would you make them show up?** The missing barrier and the uninitialized entries, because timing and leftover values decide. Fill shared memory with NaN at the start of the kernel, vary the block size and the number of blocks, and run the same input many times.
- **Which tools find such bugs, and which ones can they not find?** `compute-sanitizer` with its `racecheck` tool finds hazards in shared memory, `initcheck` finds reads of global memory that was never written, and `memcheck` finds accesses out of bounds. The race on `out` is between blocks in global memory, which `racecheck` does not cover, so you find that one by reading.
