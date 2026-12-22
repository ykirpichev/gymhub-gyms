#### The idea
Each output `y[r]` is a dot product of one row with `x`. Give each row to a **warp**: the 32 lanes read 32
consecutive elements of the row at a time, which coalesces, then combine their partial sums with shuffles. One thread
per row would make each warp read 32 different rows at once, strided by `K`.

#### A solution
```cuda
__device__ float warp_sum(float v) {          // lane 0 ends up with the warp's total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__global__ void matvec_kernel(const float* A, const float* x, float* y, int M, int K) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= M) return;                       // the whole warp leaves together
    const float* a = A + (size_t)row * K;
    float s = 0.0f;
    for (int k = lane; k < K; k += 32) s += a[k] * x[k];
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int K) {
    int threads = 256;                          // 8 rows per block
    matvec_kernel<<<(M + 7) / 8, threads>>>(A, x, y, M, K);
    cudaDeviceSynchronize();
}
```

#### What it costs
The matrix dominates: `4MK` bytes for `2MK` FLOPs, intensity 1/2. Memory-bound, so the target is `4MK / bandwidth`.
`x` is re-read by every row but stays in L1/L2. This is exactly the shape of batch-1 LLM decoding, which is why
decoding speed is set by how fast the weights stream from memory.

Times on a Jetson Orin:

| Version | Time | Against PyTorch |
| --- | --- | --- |
| One thread per row | 14.6 ms | 0.36x |
| One warp per row | 4.7 ms | 1.07x |

Both kernels read the same bytes. Only the second one reads neighbouring addresses at the same time.

#### Pitfalls
- One thread per row: correct and several times slower, because the loads are strided.
- Very short rows (`K < 32`) leave lanes idle; then several rows per warp is better.
- `float4` loads help further, but need `K % 4 == 0` and 16-byte alignment; handle the tail separately.

#### Follow-up answers

- **One thread per row or one warp per row? Which loads coalesce in a row-major matrix?** One warp per row. Its lanes read 32 consecutive elements, which coalesce. With one thread per row, neighbouring lanes read addresses a whole row apart, and each load fetches 32 sectors to use 4 bytes of each.
- **Why is LLM decoding at batch size 1 essentially a sequence of matvecs, and what bounds its speed?** One new token means one vector through every weight matrix, so each weight is read once and used once. The speed limit is `model bytes / memory bandwidth`: a 14 GB model on a 3 TB/s GPU cannot pass about 210 tokens per second.
- **How would the kernel change for a column-major matrix?** The roles flip. One thread per output row now coalesces: 32 lanes read 32 consecutive rows of column `k`, then move to column `k + 1` and each adds `A[r, k] * x[k]` to its own sum. No reduction is needed.
