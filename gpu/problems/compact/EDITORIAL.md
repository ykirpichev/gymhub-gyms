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

#### What it costs
`X` is read twice and `Y` written once: 12 bytes per element against a floor of 8, so about two thirds of the copy
peak is the ceiling for this design. The single-thread scan over `N / 256` integers is the first thing to replace
(for the benchmark it is 131,072 values, a visible fraction of the run). Then let each thread take several
elements, and finally merge the count and scatter passes with decoupled look-back so that `X` is read once.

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
