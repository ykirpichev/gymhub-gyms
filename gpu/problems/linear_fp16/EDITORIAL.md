#### The idea
A Tensor Core GEMM whose second operand is read as stored (`W` is `N × K`, so its rows run along `K`), with an
epilogue that adds the bias, applies ReLU and converts to FP16 while the result is still on chip.

#### A solution
The baseline: one warp per 16 × 16 output tile, fragments loaded from global memory, a fused epilogue through a
small shared-memory buffer.

```cuda
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define WARPS_X 4
#define WARPS_Y 4

// Block: (32 * WARPS_X) x WARPS_Y threads; warp (wx, wy) owns one 16 x 16 tile of Y.
__global__ void linear_kernel(const __half* X, const __half* W, const float* b, __half* Y,
                              int M, int N, int K) {
    __shared__ float out[WARPS_X * WARPS_Y][256];
    int wx = threadIdx.x / 32, wy = threadIdx.y, lane = threadIdx.x % 32;
    int warp = wy * WARPS_X + wx;
    int m0 = (blockIdx.y * WARPS_Y + wy) * 16;
    int n0 = (blockIdx.x * WARPS_X + wx) * 16;
    if (m0 >= M || n0 >= N) return;                            // uniform across the warp

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, X + (size_t)m0 * K + k, K);  // rows m0.., columns k..
        wmma::load_matrix_sync(bf, W + (size_t)n0 * K + k, K); // B[k][n] = W[n][k]: column-major, ld = K
        wmma::mma_sync(acc, a, bf, acc);
    }

    // Epilogue: FP32 tile -> shared -> bias, ReLU, FP16 -> global.
    wmma::store_matrix_sync(out[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int t = 0; t < 8; t++) {
        int e = lane * 8 + t;                                   // 8 consecutive elements: half a tile row
        int row = e / 16, col = e % 16;
        float v = out[warp][e] + b[n0 + col];
        Y[(size_t)(m0 + row) * N + n0 + col] = __float2half(fmaxf(v, 0.0f));
    }
}

extern "C" void solve(const __half* X, const __half* W, const float* b, __half* Y, int M, int N, int K) {
    dim3 threads(32 * WARPS_X, WARPS_Y);
    dim3 blocks((N / 16 + WARPS_X - 1) / WARPS_X, (M / 16 + WARPS_Y - 1) / WARPS_Y);
    linear_kernel<<<blocks, threads>>>(X, W, b, Y, M, N, K);
    cudaDeviceSynchronize();
}
```

PyTorch: `Y.copy_(torch.relu(X.float() @ W.float().T + b).half())` matches the reference; `torch.relu(X @ W.T + b)`
on the FP16 tensors is the Tensor Core version (it rounds the product to FP16 before adding the bias, which stays
inside the tolerance).

Triton, for comparison, where the fused epilogue is three lines:

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(0, K, BLOCK_K):
    x = tl.load(x_ptr + (offs_m[:, None] * K + k + offs_k[None, :]))
    w = tl.load(w_ptr + (offs_n[:, None] * K + k + offs_k[None, :]))
    acc += tl.dot(x, tl.trans(w))                                # FP16 x FP16 -> FP32
acc = tl.maximum(acc + tl.load(b_ptr + offs_n)[None, :], 0.0)
tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))
```

#### What it costs
`2MNK` FLOPs at Tensor Core rate. The baseline re-reads every tile of `X` once per warp column and every tile of `W`
once per warp row, straight from L2, so it is limited by memory traffic rather than by the Tensor Cores. Staging one
64 × 16 tile of each operand per K step in shared memory cuts global loads by 4; larger block tiles, several
accumulator fragments per warp and a second stage filled by `cp.async` are the remaining steps toward cuBLAS.

The fused epilogue writes `2 B` per output element once. Unfused, the same layer writes `4 B` (FP32 GEMM result),
then reads and writes it for the bias, again for the ReLU, and again for the conversion.

#### Pitfalls
- Declaring the B fragment `row_major` and loading from `W`: that multiplies by `W` instead of `W.T`. It passes the
  16 × 16 × 16 case only if you are unlucky enough to test with a symmetric matrix.
- Converting the accumulator to FP16 before adding the bias: two roundings instead of one.
- Skipping `__syncwarp()` between `store_matrix_sync` and the per-lane reads of `out`.
- An FP16 accumulator fragment: fast, and wrong by percents for `K = 4096`.
