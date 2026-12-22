#### The idea
A scan has a dependency chain, but it can be done in three data-parallel passes:
1. Each block scans its own 1,024 elements (warp shuffles inside a warp, then a scan of the 32 warp totals) and
   writes its block total.
2. Scan the block totals: the same kernel, recursively.
3. Add each block's offset (the scanned total of all blocks before it) to its elements.

#### A solution
```cuda
__device__ float block_scan(float v, float* warp_tot) {     // inclusive; blockDim.x == 1024
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        float n = __shfl_up_sync(0xffffffff, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = warp_tot[lane];
        for (int o = 1; o < 32; o <<= 1) {
            float n = __shfl_up_sync(0xffffffff, t, o);
            if (lane >= o) t += n;
        }
        warp_tot[lane] = t;
    }
    __syncthreads();
    return warp > 0 ? v + warp_tot[warp - 1] : v;
}

__global__ void scan_blocks(const float* in, float* out, float* sums, int n) {
    __shared__ float warp_tot[32];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = block_scan(i < n ? in[i] : 0.0f, warp_tot);   // every thread takes part
    if (i < n) out[i] = v;
    if (threadIdx.x == blockDim.x - 1) sums[blockIdx.x] = v;
}

__global__ void add_offsets(float* out, const float* sums, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && i < n) out[i] += sums[blockIdx.x - 1];
}

static void scan(const float* in, float* out, int n) {
    int blocks = (n + 1023) / 1024;
    float* sums;
    cudaMalloc(&sums, blocks * sizeof(float));
    scan_blocks<<<blocks, 1024>>>(in, out, sums, n);
    if (blocks > 1) {
        scan(sums, sums, blocks);           // in place: each thread reads its element before writing it
        add_offsets<<<blocks, 1024>>>(out, sums, n);
    }
    cudaFree(sums);
}

extern "C" void solve(const float* A, float* B, int N) {
    scan(A, B, N);
    cudaDeviceSynchronize();
}
```

#### A faster version
One kernel and one trip over the array. A block computes its chunk's total and publishes it, then looks back over the
blocks before it until one of them has published the total of everything up to its end. On a Jetson Orin the kernels above
take about 22 ms, a version that only sums in its first pass takes 7.4 ms, and this one 6.1 ms. PyTorch takes 4.9 ms.

```cuda
#define THREADS 256
#define EACH 16                      // consecutive values per thread
#define CHUNK (THREADS * EACH)       // so a block owns 4096 values

// Turns every thread's v into the sum over threads 0 .. this one. THREADS is a multiple of 32.
__device__ float block_scan(float v) {
    __shared__ float before[THREADS / 32 + 1];                 // before[w] = sum of all warps before w
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int o = 1; o < 32; o <<= 1) {
        float n = __shfl_up_sync(0xffffffff, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) before[warp + 1] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        before[0] = 0.0f;
        for (int w = 1; w <= THREADS / 32; ++w) before[w] += before[w - 1];
    }
    __syncthreads();
    v += before[warp];
    __syncthreads();
    return v;
}

// What a block publishes: the high half says what the low half holds.
enum { NOTHING = 0, CHUNK_SUM = 1, PREFIX = 2 };
__device__ unsigned long long pack(unsigned int kind, float v) {
    return ((unsigned long long)kind << 32) | __float_as_uint(v);
}

__global__ void scan_kernel(const float* A, float* B, volatile unsigned long long* state, int N) {
    __shared__ float4 s4[CHUNK / 4];                           // float4, so that it is aligned for float4
    float* s = (float*)s4;
    __shared__ float start;
    const int b = blockIdx.x, base = b * CHUNK, t = threadIdx.x;
    for (int e = t; e < CHUNK / 4; e += THREADS) {             // load along the array: coalesced
        int i = base + 4 * e;
        if (i + 4 <= N) s4[e] = *(const float4*)(A + i);
        else for (int j = 0; j < 4; ++j) s[4 * e + j] = i + j < N ? A[i + j] : 0.0f;
    }
    __syncthreads();
    float mine = 0.0f;                                         // then work on 16 neighbours
    for (int j = 0; j < EACH; ++j) mine += s[t * EACH + j];
    float end = block_scan(mine);

    if (t == THREADS - 1) {                                    // one thread talks to the other blocks
        if (b > 0) state[b] = pack(CHUNK_SUM, end);
        float before = 0.0f;
        for (int p = b - 1; p >= 0; --p) {                     // look back until someone knows a full prefix
            unsigned long long x;
            do x = state[p]; while ((x >> 32) == NOTHING);
            before += __uint_as_float((unsigned int)x);
            if ((x >> 32) == PREFIX) break;
        }
        state[b] = pack(PREFIX, before + end);
        start = before;
    }
    __syncthreads();

    float running = start + (end - mine);
    for (int j = 0; j < EACH; ++j) { running += s[t * EACH + j]; s[t * EACH + j] = running; }
    __syncthreads();
    for (int e = t; e < CHUNK / 4; e += THREADS) {
        int i = base + 4 * e;
        if (i + 4 <= N) *(float4*)(B + i) = s4[e];
        else for (int j = 0; j < 4 && i + j < N; ++j) B[i + j] = s[4 * e + j];
    }
}

extern "C" void solve(const float* A, float* B, int N) {
    int blocks = (N + CHUNK - 1) / CHUNK;
    unsigned long long* state;
    cudaMalloc(&state, blocks * sizeof(*state));
    cudaMemset(state, 0, blocks * sizeof(*state));             // every block: NOTHING yet
    scan_kernel<<<blocks, THREADS>>>(A, B, state, N);
    cudaDeviceSynchronize();
    cudaFree(state);
}
```

#### What it costs
The first version reads `A` once, writes `B`, and re-reads and re-writes `B` in pass 3: about 16 bytes per element
instead of the minimum 8. The faster version moves 8. Production scans (CUB's *decoupled look-back*) work the same way.

#### Pitfalls
- `__shared__ float s[N]` is only aligned to 4 bytes. A `float4` load from it can fail with a "misaligned address" error,
  depending on what else is in shared memory. Declare the array as `float4` and use a `float*` to it.
- In the look-back, publishing the number and its mark in two stores: another block can see the mark before the number.
- An exclusive scan by mistake (shifted by one): the task wants `B[i]` to include `A[i]`.
- `__shfl_up_sync` returns the lane's own value when `lane < o`; the `if (lane >= o)` guard is what makes it right.
- Hillis–Steele in shared memory without double buffering reads values that were updated in the same step.
- `cudaMalloc` inside the timed call costs time; allocate once if you optimize further.

#### Follow-up answers

- **Explain the up-sweep and down-sweep, and why the work-efficient scan does O(n) additions.** The up-sweep builds a tree of partial sums, `n - 1` additions. The down-sweep pushes each node's prefix to its children, about `n` more. The total is `O(n)`, while the simple Hillis–Steele scan adds at every one of `log n` steps, `O(n log n)`. Inside a warp, that simple form is still faster, because all 32 lanes run anyway.
- **How do you scan an array larger than one block? (Scan blocks, scan the block sums, add back.)** Scan each block on its own, scan the array of block totals, then add to each block the total of everything before it. If the totals do not fit in one block, apply the same method to them.
- **Name two algorithms built on scan. (Stream compaction, radix sort, top-p sampling.)** Stream compaction uses a scan of the keep flags as output positions. Radix sort scans digit counts to find where each bucket starts. Top-p sampling scans the sorted probabilities to find where the running total passes `p`.
