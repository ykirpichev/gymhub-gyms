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

#### A faster version
The same four changes as in the faster `gemm_fp16`: 128 × 128 block tiles in shared memory, one 16-byte load per thread and
step, 2 × 2 accumulator fragments per warp, and the next load issued before the current tile is multiplied. `W` is read
along its rows, so both shared tiles have the same 128 × 16 shape. The epilogue runs once per fragment.

```cuda
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define BM 128                      // the block's tile of Y is BM x BN
#define BN 128
#define BK 16

// 512 threads = 16 warps in a 4 x 4 grid; each warp owns 32 x 32 of Y as 2 x 2 accumulator fragments.
__global__ void linear_kernel(const __half* X, const __half* W, const float* b, __half* Y, int M, int N, int K) {
    __shared__ __align__(16) __half Xs[BM][BK], Ws[BN][BK];   // both operands are read along their rows
    __shared__ float out[16][256];
    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    // A step needs 128 x 16 halves of X and as many of W: 512 loads of 16 bytes, exactly one per thread.
    bool loads_x = t < 256;
    int row = (t % 256) / 2, col = (t % 2) * 8;
    uint4* slot = reinterpret_cast<uint4*>(loads_x ? &Xs[row][col] : &Ws[row][col]);
    bool inside = loads_x ? m0 + row < M : n0 + row < N;
    const __half* from = loads_x ? X + (size_t)(m0 + row) * K + col : W + (size_t)(n0 + row) * K + col;
    uint4 zero = make_uint4(0, 0, 0, 0);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> w[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(acc[i / 2][i % 2], 0.0f);
    int wm = (warp / 4) * 32, wn = (warp % 4) * 32;

    uint4 next = inside ? *reinterpret_cast<const uint4*>(from) : zero;
    for (int k = 0; k < K; k += BK) {
        *slot = next;                                     // waits here for the load issued one step ago
        __syncthreads();
        from += BK;                                       // start the next load, then compute while it is in flight
        next = (inside && k + BK < K) ? *reinterpret_cast<const uint4*>(from) : zero;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            wmma::load_matrix_sync(a[i], &Xs[wm + 16 * i][0], BK);
            wmma::load_matrix_sync(w[i], &Ws[wn + 16 * i][0], BK);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) wmma::mma_sync(acc[i / 2][i % 2], a[i / 2], w[i % 2], acc[i / 2][i % 2]);
        __syncthreads();
    }

    // Epilogue, one 16 x 16 fragment at a time: FP32 -> shared -> bias, ReLU, FP16 -> global.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = m0 + wm + 16 * (i / 2), n = n0 + wn + 16 * (i % 2);
        if (m >= M || n >= N) continue;                   // the same for the whole warp
        wmma::store_matrix_sync(out[warp], acc[i / 2][i % 2], 16, wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int e = 0; e < 8; ++e) {                     // 8 consecutive elements: half a tile row
            int r = (lane * 8 + e) / 16, c = (lane * 8 + e) % 16;
            float v = out[warp][lane * 8 + e] + b[n + c];
            Y[(size_t)(m + r) * N + n + c] = __float2half(fmaxf(v, 0.0f));
        }
        __syncwarp();                                     // out[warp] is reused by the next fragment
    }
}

extern "C" void solve(const __half* X, const __half* W, const float* b, __half* Y, int M, int N, int K) {
    dim3 blocks((N + BN - 1) / BN, (M + BM - 1) / BM);
    linear_kernel<<<blocks, 512>>>(X, W, b, Y, M, N, K);
    cudaDeviceSynchronize();
}
```

#### What it costs
`2MNK` FLOPs at Tensor Core rate. The baseline re-reads every tile of `X` once per warp column and every tile of `W`
once per warp row, straight from L2, so it is limited by memory traffic rather than by the Tensor Cores. The faster
version loads each value once for 128 outputs. On a Jetson Orin it takes 99 ms against 184 ms, 1.8 times
faster than the FP32 reference: silver. A larger `BK` and a second stage filled by `cp.async` are the
remaining steps toward cuBLAS.

The fused epilogue writes `2 B` per output element once. Unfused, the same layer writes `4 B` (FP32 GEMM result),
then reads and writes it for the bias, again for the ReLU, and again for the conversion.

#### Pitfalls
- Declaring the B fragment `row_major` and loading from `W`: that multiplies by `W` instead of `W.T`. It passes the
  16 × 16 × 16 case only if you are unlucky enough to test with a symmetric matrix.
- Converting the accumulator to FP16 before adding the bias: two roundings instead of one.
- Skipping `__syncwarp()` between `store_matrix_sync` and the per-lane reads of `out`.
- An FP16 accumulator fragment: fast, and wrong by percents for `K = 4096`.

#### Follow-up answers

- **What does fusing the epilogue save, in bytes per output element?** The fused kernel writes 2 bytes per output element. Separate kernels write the FP32 product (4), read and write it for the bias (8) and again for ReLU (8), then read it and write FP16 (6): 26 bytes in total, so fusing saves 24.
- **Why accumulate in FP32 when both the inputs and the output are FP16?** The sum has thousands of terms. FP16 keeps 11 significant bits, so once the total reaches 2048 it cannot register an addition smaller than 1. Rounding the finished sum to FP16 costs one small error; rounding after every addition costs thousands.
- **Which lane of the warp holds which element of the accumulator, and why does the epilogue need to know?** WMMA does not document it: the layout of a fragment is opaque. The bias depends on the output column, so the epilogue must know each value's position. That is why the solution stores the fragment to shared memory in a known order first. With the PTX `mma.sync` instruction the layout is documented, and the epilogue can stay in registers.
