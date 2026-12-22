#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define BM 128                      // the block's tile of C is BM x BN
#define BN 128
#define BK 16                       // K advances one Tensor Core tile at a time
#define PAD 8                       // 8 extra halves per row of the B tile, against bank conflicts

// 512 threads = 16 warps in a 4 x 4 grid; each warp owns 32 x 32 of C as 2 x 2 accumulator fragments.
__global__ void gemm_kernel(const __half* A, const __half* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) __half As[BM][BK], Bs[BK][BN + PAD];
    int t = threadIdx.x, warp = t / 32;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    // A step needs 128 x 16 halves of A and 16 x 128 of B: 512 loads of 16 bytes, exactly one per thread.
    bool loads_a = t < 256;
    int row = loads_a ? t / 2 : (t - 256) / 16;
    int col = loads_a ? (t % 2) * 8 : (t % 16) * 8;
    uint4* slot = reinterpret_cast<uint4*>(loads_a ? &As[row][col] : &Bs[row][col]);
    bool inside = loads_a ? m0 + row < M : n0 + col < N;
    const __half* from = loads_a ? A + (size_t)(m0 + row) * K + col : B + (size_t)row * N + n0 + col;
    size_t step = loads_a ? BK : (size_t)BK * N;
    uint4 zero = make_uint4(0, 0, 0, 0);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) wmma::fill_fragment(c[i / 2][i % 2], 0.0f);
    int wm = (warp / 4) * 32, wn = (warp % 4) * 32;       // where this warp's 32 x 32 starts in the block

    uint4 next = inside ? *reinterpret_cast<const uint4*>(from) : zero;
    for (int k = 0; k < K; k += BK) {
        *slot = next;                                     // waits here for the load issued one step ago
        __syncthreads();
        from += step;                                     // start the next load, then compute while it is in flight
        next = (inside && k + BK < K) ? *reinterpret_cast<const uint4*>(from) : zero;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            wmma::load_matrix_sync(a[i], &As[wm + 16 * i][0], BK);
            wmma::load_matrix_sync(b[i], &Bs[0][wn + 16 * i], BN + PAD);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) wmma::mma_sync(c[i / 2][i % 2], a[i / 2], b[i % 2], c[i / 2][i % 2]);
        __syncthreads();                                  // everyone is done with As and Bs
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = m0 + wm + 16 * (i / 2), n = n0 + wn + 16 * (i % 2);
        if (m < M && n < N) wmma::store_matrix_sync(C + (size_t)m * N + n, c[i / 2][i % 2], N, wmma::mem_row_major);
    }
}

extern "C" void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    dim3 blocks((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_kernel<<<blocks, 512>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
