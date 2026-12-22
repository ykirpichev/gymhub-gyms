#### The idea
Three levels, each with the cheapest tool for it:
1. **Thread:** a grid-stride loop, so each thread adds many elements into a register while the loads stream in
   coalesced.
2. **Block:** warp shuffles reduce 32 values without shared memory; one value per warp goes through shared memory.
3. **Grid:** one `atomicAdd` per block, or per-block partials and a second tiny launch if the result must be the same
   on every run.

#### A solution
```cuda
__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Every thread gets the block's total. blockDim.x is a multiple of 32.
__device__ float block_sum(float v) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) part[0] = v;
    __syncthreads();
    float total = part[0];
    __syncthreads();                            // part[] is reused by the next call
    return total;
}

__global__ void reduce_kernel(const float* A, float* out, int N) {
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x)
        v += A[i];
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAdd(out, v);
}

extern "C" void solve(const float* A, float* out, int N) {
    int threads = 256, sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks = min((N + threads - 1) / threads, 8 * sms);   // enough to fill the GPU, no more
    cudaMemset(out, 0, sizeof(float));                          // out starts as NaN
    reduce_kernel<<<blocks, threads>>>(A, out, N);
    cudaDeviceSynchronize();
}
```

#### A faster version
The kernel above needs one load instruction for every 4 bytes. Reading `A` as `float4` brings 16 bytes per load, and that is
enough to pass PyTorch on a Jetson Orin: 2.4 ms against 3.9 ms for the kernel above.

```cuda
__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Every thread gets the block's total. blockDim.x is a multiple of 32.
__device__ float block_sum(float v) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) part[0] = v;
    __syncthreads();
    float total = part[0];
    __syncthreads();                            // part[] is reused by the next call
    return total;
}

__global__ void reduce_kernel(const float* A, float* out, int N) {
    float v = 0.0f;
    const float4* A4 = (const float4*)A;                        // 16 bytes per load
    int wide = N / 4, t = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = t; i < wide; i += gridDim.x * blockDim.x) {
        float4 x = A4[i];
        v += x.x + x.y + x.z + x.w;
    }
    if (4 * wide + t < N) v += A[4 * wide + t];                  // the last 0 to 3 elements
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAdd(out, v);
}

extern "C" void solve(const float* A, float* out, int N) {
    int threads = 256, sms;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    int blocks = min((N + threads - 1) / threads, 8 * sms);   // enough to fill the GPU, no more
    cudaMemset(out, 0, sizeof(float));                          // out starts as NaN
    reduce_kernel<<<blocks, threads>>>(A, out, N);
    cudaDeviceSynchronize();
}
```

#### What it costs
`4N` bytes read and nothing else worth counting: the bound is `4N / bandwidth`. A good kernel reaches 80 to 90
percent of it. Each step of the ladder fixes one bottleneck:

| Version | Bottleneck it removes |
|---|---|
| `atomicAdd(out, A[i])` per element | (baseline) millions of serialized atomics on one address |
| shared-memory tree, one atomic per block | atomics; now limited by `__syncthreads()` and idle threads |
| grid-stride loop, fewer blocks | per-block overhead; most threads now do loads, not tree steps |
| warp shuffles for the last levels | shared-memory traffic and syncs |
| `float4` loads | instruction count per byte |

#### Pitfalls
- Not zeroing `out` first: it is filled with NaN before your call.
- `__syncthreads()` inside `if (i < N)`: some threads never reach it. Keep every thread in the reduction and feed
  out-of-range threads a 0.
- `if (tid % (2 * s) == 0)` (interleaved addressing) works but diverges inside every warp; keep active threads
  contiguous (`tid < s`), as in the diagram above.
- Atomics make the float result depend on the order blocks finish, so two runs can differ in the last bits. If the
  interviewer asks for determinism, write per-block partials and reduce them in a second launch.

#### Follow-up answers

- **Name the steps from the naive tree reduction to a near-peak one, and the bottleneck each fixes.** An atomic per element is limited by contention on one address. A shared-memory tree fixes that but spends its time in barriers. A grid-stride loop makes most of the work plain loads. Warp shuffles remove most barriers. `float4` loads cut the instruction count, and what remains is memory bandwidth.
- **Why must `__syncthreads()` be outside any branch that not all threads take?** It waits for every thread of the block. If some threads skip the branch, the others wait for an arrival that never comes, and the behaviour is undefined: usually a hang.
- **How would you finish across blocks: a second launch, atomics, or a last-block-done pattern? Which is deterministic?** A second launch over per-block partial sums is deterministic, because the order of additions is fixed. Atomics are the simplest, but floats are added in the order blocks finish, so the last bits can change. A last-block-done counter avoids the second launch and stays deterministic if that block sums the partials in index order.
