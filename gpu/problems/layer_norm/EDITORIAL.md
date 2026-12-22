#### The idea
One block per row, like `row_softmax`. Two reductions: the mean, then the variance around it. Then one map that
normalizes, scales by `gamma` and shifts by `beta`.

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

__global__ void layer_norm_kernel(const float* X, const float* gamma, const float* beta, float* Y,
                                  int cols, float eps) {
    const float* x = X + (size_t)blockIdx.x * cols;
    float* y = Y + (size_t)blockIdx.x * cols;
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += x[c];
    float mean = block_sum(s) / cols;
    float q = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) { float d = x[c] - mean; q += d * d; }
    float rstd = rsqrtf(block_sum(q) / cols + eps);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        y[c] = (x[c] - mean) * rstd * gamma[c] + beta[c];
}

extern "C" void solve(const float* X, const float* gamma, const float* beta, float* Y, int rows, int cols, float eps) {
    layer_norm_kernel<<<rows, 256>>>(X, gamma, beta, Y, cols, eps);
    cudaDeviceSynchronize();
}
```

#### What it costs
Memory-bound: 8 bytes per element plus `gamma` and `beta`, which every row shares and which stay in cache.

The two-pass variance is the safe one. The one-pass formula `E[x²] − E[x]²` subtracts two large, nearly equal
numbers when the mean is big compared with the spread, and loses most of its digits. If you want one pass, use
**Welford's** running mean and M2, which also merge across threads.

Times on a Jetson Orin:

| Version | Time | Against PyTorch |
| --- | --- | --- |
| One thread per row | 44.9 ms | 0.22x |
| One warp per row | 8.4 ms | 1.15x |
| One block per row | 5.5 ms | 1.79x |

#### Pitfalls
- Dividing by `cols - 1`: layer norm uses the population variance.
- Putting `eps` outside the square root changes the result for small variances.
- Forgetting that `gamma` and `beta` index by column, not by row.

#### Follow-up answers

- **Compute mean and variance in one pass. Which formula is numerically safe? (Welford, or a two-pass in registers.)** Welford's method, which updates the mean and the sum of squared deviations together, and whose partial results can be merged across threads. `E[x²] - E[x]²` subtracts two large, close numbers and loses digits when the mean is large. If the row is already in registers, two passes over them are just as safe and cost no traffic.
- **What does the backward need from the forward pass, to avoid recomputing?** The normalized values (or `x`, the mean and the reciprocal standard deviation), plus `gamma`. Saving one `rstd` per row is cheap, and with it the normalized row can be rebuilt from `x` or from the output.
- **What changes for RMSNorm, and why do recent LLMs prefer it?** RMSNorm drops the mean and the shift: one reduction and one parameter vector. It is cheaper, it fuses more easily with its neighbours, and models trained with it reach about the same quality.
