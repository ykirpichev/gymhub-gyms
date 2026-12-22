#### The idea
Flags, scan, scatter. Inside a warp the scan is a ballot and a population count; inside a block it is a sum over a
few per-warp counts; across blocks it is a scan over one integer per block.

#### A solution
```cuda
#define BLOCK 256

__device__ unsigned keep_mask(const float* X, size_t i, size_t N) {
    bool keep = i < N && X[i] > 0.0f;                        // computed by every lane, then voted on
    return __ballot_sync(0xffffffff, keep);
}

__global__ void count_kernel(const float* X, int* block_count, size_t N) {
    __shared__ int warp_count[BLOCK / 32];
    size_t i = (size_t)blockIdx.x * BLOCK + threadIdx.x;
    unsigned m = keep_mask(X, i, N);
    if (threadIdx.x % 32 == 0) warp_count[threadIdx.x / 32] = __popc(m);
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int w = 0; w < BLOCK / 32; w++) total += warp_count[w];
        block_count[blockIdx.x] = total;
    }
}

// Exclusive scan of block_count into block_offset. One thread: there are only N / 256 values, and this
// keeps the editorial short. Replace it with your prefix_sum kernel (or look-back) to finish the job.
__global__ void scan_kernel(const int* block_count, int* block_offset, int blocks, int* total) {
    int running = 0;
    for (int b = 0; b < blocks; b++) {
        block_offset[b] = running;
        running += block_count[b];
    }
    *total = running;
}

__global__ void scatter_kernel(const float* X, float* Y, const int* block_offset, size_t N) {
    __shared__ int warp_count[BLOCK / 32];
    size_t i = (size_t)blockIdx.x * BLOCK + threadIdx.x;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned m = keep_mask(X, i, N);
    if (lane == 0) warp_count[warp] = __popc(m);
    __syncthreads();
    if ((m >> lane) & 1u) {
        int base = block_offset[blockIdx.x];
        for (int w = 0; w < warp; w++) base += warp_count[w];
        Y[base + __popc(m & ((1u << lane) - 1u))] = X[i];
    }
}

__global__ void zero_tail_kernel(float* Y, const int* total, size_t N) {
    size_t i = (size_t)(*total) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Y[i] = 0.0f;
}

extern "C" void solve(const float* X, float* Y, int* count, int N) {
    int blocks = (N + BLOCK - 1) / BLOCK;
    int *block_count, *block_offset;
    cudaMalloc(&block_count, blocks * sizeof(int));
    cudaMalloc(&block_offset, blocks * sizeof(int));
    count_kernel<<<blocks, BLOCK>>>(X, block_count, (size_t)N);
    scan_kernel<<<1, 1>>>(block_count, block_offset, blocks, count);
    scatter_kernel<<<blocks, BLOCK>>>(X, Y, block_offset, (size_t)N);
    zero_tail_kernel<<<blocks, BLOCK>>>(Y, count, (size_t)N);   // more threads than needed; the guard stops them
    cudaDeviceSynchronize();
    cudaFree(block_count);
    cudaFree(block_offset);
}
```

#### A faster version
Three changes. Each thread takes 16 values, so there are 16 times fewer counts. The kept values are packed in shared memory
first and leave as one dense run. And blocks pass their counts along by look-back, as in `prefix_sum`, so `X` is read only
once. On a Jetson Orin this takes about 18 ms against 52 ms for the kernels above. The same kernel with a separate counting
pass takes 21 ms, so most of the gain comes from the first two changes.

```cuda
#define THREADS 256
#define EACH 16                      // consecutive values per thread
#define CHUNK (THREADS * EACH)       // so a block owns 4096 values

// Turns every thread's v into the sum over threads 0 .. this one.
__device__ int block_scan(int v) {
    __shared__ int before[THREADS / 32 + 1];                   // before[w] = sum of all warps before w
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 1; o < 32; o <<= 1) {
        int n = __shfl_up_sync(0xffffffff, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) before[warp + 1] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        before[0] = 0;
        for (int w = 1; w <= THREADS / 32; ++w) before[w] += before[w - 1];
    }
    __syncthreads();
    v += before[warp];
    __syncthreads();
    return v;
}

// What a block publishes: the high half says what the low half holds.
enum { NOTHING = 0, CHUNK_COUNT = 1, PREFIX = 2 };
__device__ unsigned long long pack(unsigned int kind, int v) {
    return ((unsigned long long)kind << 32) | (unsigned int)v;
}

__global__ void compact_kernel(const float* X, float* Y, int* total, volatile unsigned long long* state,
                               int N, int blocks) {
    __shared__ float4 in4[CHUNK / 4], kept4[CHUNK / 4];        // float4, so that they are aligned for float4
    __shared__ int start, count;
    float *in = (float*)in4, *kept = (float*)kept4;
    const int b = blockIdx.x, t = threadIdx.x;
    const size_t base = (size_t)b * CHUNK;
    for (int e = t; e < CHUNK / 4; e += THREADS) {             // load along the array: coalesced
        size_t i = base + 4 * e;
        if (i + 4 <= N) in4[e] = *(const float4*)(X + i);
        else for (int j = 0; j < 4; ++j) in[4 * e + j] = i + j < N ? X[i + j] : 0.0f;
    }
    __syncthreads();
    int mine = 0;                                              // then work on 16 neighbours
    for (int j = 0; j < EACH; ++j) mine += in[t * EACH + j] > 0.0f;
    int end = block_scan(mine), at = end - mine;
    for (int j = 0; j < EACH; ++j) if (in[t * EACH + j] > 0.0f) kept[at++] = in[t * EACH + j];

    if (t == THREADS - 1) {                                    // one thread talks to the other blocks
        if (b > 0) state[b] = pack(CHUNK_COUNT, end);
        int before = 0;
        for (int p = b - 1; p >= 0; --p) {                     // look back until someone knows a full prefix
            unsigned long long x;
            do x = state[p]; while ((x >> 32) == NOTHING);
            before += (int)x;
            if ((x >> 32) == PREFIX) break;
        }
        state[b] = pack(PREFIX, before + end);
        if (b == blocks - 1) *total = before + end;
        start = before;
        count = end;
    }
    __syncthreads();
    for (int e = t; e < count; e += THREADS) Y[start + e] = kept[e];   // one dense run per block
}

__global__ void zero_tail_kernel(float* Y, const int* total, int N) {
    size_t i = (size_t)*total + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Y[i] = 0.0f;
}

extern "C" void solve(const float* X, float* Y, int* count, int N) {
    int blocks = (N + CHUNK - 1) / CHUNK;
    unsigned long long* state;
    cudaMalloc(&state, blocks * sizeof(*state));
    cudaMemset(state, 0, blocks * sizeof(*state));             // every block: NOTHING yet
    compact_kernel<<<blocks, THREADS>>>(X, Y, count, state, N, blocks);
    zero_tail_kernel<<<(N + 255) / 256, 256>>>(Y, count, N);
    cudaDeviceSynchronize();
    cudaFree(state);
}
```

#### What it costs
With half of the values kept, the first version reads `X` twice and writes `Y` once, 12 bytes per element, and its
single-thread scan walks over `N / 256` integers: 131,072 of them on the benchmark, while the rest of the GPU waits. On a
Jetson Orin a parallel scan alone brings 52 ms down to 32 ms. The faster version reads `X` once: 8 bytes per element.

#### Pitfalls
- A ballot inside `if (i < N)`: lanes past the end skip it and the result is undefined. Vote on a predicate that
  already includes the bounds check.
- `(1u << lane) - 1u` is safe for every lane; `1u << 32` would not be.
- Using `atomicAdd` on a global cursor for the block offsets: right elements, wrong order.
- Forgetting the tail: `Y` is poisoned with NaN before your code runs, so unwritten elements fail the check.
- `count` is a device pointer. Write it from a kernel (as above) or with `cudaMemcpy`, not with `count[0] = ...` on
  the host.

#### Follow-up answers

- **Why does an exclusive scan of the flags give the output index?** It counts the kept elements strictly before position `i`, which is exactly the index where element `i` belongs. Two kept elements never get the same count, so the writes cannot collide.
- **What does the `atomicAdd` version give up, and when is that acceptable?** It gives up order: elements land in the order threads reach the counter, which changes between runs. That is fine when the result is treated as a set, such as a worklist of active items. A counter shared by all threads can also become a bottleneck.
- **How would you compact key–value pairs, or keep by a mask that is already computed?** Compute the positions once from the keys and scatter both arrays with them. With a ready-made mask, count and scan the mask instead of testing `X`, which also cuts the first pass to one byte per element.
