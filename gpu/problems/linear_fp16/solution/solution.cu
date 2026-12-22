#include <cuda_runtime.h>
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
