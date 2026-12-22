#### The idea
Every output depends on one index, so give each thread one index. The grid is rounded up to whole blocks, so the
last block has threads past the end: they must do nothing.

#### A solution
```cuda
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;   // round up
    vector_add<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
```

#### What it costs
12 bytes of traffic per element (two reads, one write) and one FLOP: arithmetic intensity 1/12, deep in memory-bound
territory. The best possible time is `12 N / bandwidth`; for `N = 2^24` on a 2 TB/s card that is about 0.1 ms. The
benchmark's GB/s figure tells you how close you got.

#### Pitfalls
- Forgetting `if (i < N)`: the extra threads of the last block write past the end of `C`.
- `N / threads` without rounding up drops the tail when `N` is not a multiple of the block size.
- Block sizes that are not a multiple of 32 waste lanes of the last warp. 128 to 512 is a good range.

#### Follow-up answers

- **What is the arithmetic intensity, and the lowest time for 2^28 floats at 3 TB/s?** One FLOP per 12 bytes, about 0.08 FLOP per byte. The traffic is `12 × 2^28 = 3.2` GB, so at 3 TB/s no kernel can finish in less than about 1.1 ms.
- **How would you size the grid: one thread per element, or a grid-stride loop with a few blocks per SM?** Both work. One thread per element is the simplest, and the hardware queues the extra blocks. A grid-stride loop over a few blocks per SM avoids launching blocks that live for one load, which is measurable when `N` is large.
- **Would `float4` loads help, and what do they require of the pointers and `n`?** They cut the number of memory instructions by four, which helps when the kernel is limited by issuing loads and not by the memory itself. The pointers must be 16-byte aligned, and the last `n % 4` elements need scalar code.
