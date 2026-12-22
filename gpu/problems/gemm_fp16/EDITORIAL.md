#### The idea
FP16 inputs and an FP32 accumulator are exactly what Tensor Cores do. The WMMA API exposes them at warp level: a warp
loads a 16 × 16 tile of `A` and of `B` into *fragments*, `mma_sync` multiplies and accumulates in FP32, and the warp
walks along `K` 16 at a time. Every test size is a multiple of 16, so there are no ragged edges.

#### A solution
```cuda
#include <mma.h>
using namespace nvcuda;

// One warp per 16 x 16 tile of C. Block: 128 x 4 threads = 4 x 4 warps = a 64 x 64 tile of C.
__global__ void gemm_wmma(const __half* A, const __half* B, float* C, int M, int N, int K) {
    int tile_m = blockIdx.y * blockDim.y + threadIdx.y;
    int tile_n = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (tile_m * 16 >= M || tile_n * 16 >= N) return;          // uniform across the warp
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + (size_t)tile_m * 16 * K + k, K);
        wmma::load_matrix_sync(b, B + (size_t)k * N + tile_n * 16, N);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + (size_t)tile_m * 16 * N + tile_n * 16, c, N, wmma::mem_row_major);
}

extern "C" void solve(const __half* A, const __half* B, float* C, int M, int N, int K) {
    dim3 threads(128, 4);
    dim3 blocks((N / 16 + 3) / 4, (M / 16 + 3) / 4);
    gemm_wmma<<<blocks, threads>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
```

#### A faster version
The kernel above loads every tile from global memory for each warp, and waits for each load. This one fixes both:
- **Shared tiles.** A block of 16 warps computes 128 × 128 of `C`. For each step of 16 along `K`, one tile of `A` and one of
  `B` go to shared memory, and every warp reads its part from there. A loaded value now serves 128 outputs, not 16.
- **Wide loads.** The two tiles are 512 loads of 16 bytes: exactly one `uint4` per thread.
- **Register tiles.** Each warp holds 2 × 2 accumulator fragments, so 2 + 2 fragment loads feed 4 `mma_sync` calls.
- **Prefetch.** The next tile's load is issued into a register before the current tile is multiplied, so the memory latency
  overlaps with the arithmetic.

```cuda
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
```

#### What it costs
`2MNK` FLOPs at Tensor Core rate, roughly 8 to 16 times the FP32 FMA rate. The first kernel loads
its fragments straight from global memory, so neighbouring warps re-read the same tiles from L2. The second one reads each
tile 8 times less often. On a Jetson
Orin it takes 93 ms against 174 ms, which is 2.3 times the time of cuBLAS: silver. What is left on the table: a larger `BK` (fewer barriers per FLOP),
bigger block tiles on GPUs with more shared memory, and `cp.async`, which copies from global to shared memory without
passing through a register.

#### Pitfalls
- Storing the next tile into shared memory before every warp has finished with the current one. The second
  `__syncthreads()` in the loop is there for that.
- Accumulating in FP16 (`half` accumulator fragment): fast, and wrong by percents for large `K`.
- Fragment layout and leading dimensions: `A` is `M × K` row-major, so its leading dimension is `K`; `B`'s is `N`.
- WMMA needs compute capability 7.0 or newer; compile with the right `-arch`.

#### Follow-up answers

- **Why are the products exact in FP32, and where does the error come from?** An FP16 number has 11 significant bits, so a product has at most 22, and FP32 holds 24. Its exponent range also covers every product. All the error comes from rounding the running sum, which is why the accumulator's precision matters and the order of summation changes the last bits.
- **What would change for BF16 inputs, and for FP8 with per-tensor scales?** BF16 has 8 significant bits, so products are exact too, and its range is that of FP32, so overflow is not a concern; the inputs themselves are coarser. For FP8, the Tensor Cores multiply the 8-bit values and accumulate in a wider format, and the per-tensor scales factor out: multiply the result once by `scale_a * scale_b` in the epilogue.
- **How would you handle `M`, `N` or `K` that are not multiples of 16?** Pad with zeros at load time: elements past the edge enter the tile as 0 and add nothing to the sum. On the output side, write only the valid part of the last tiles. The main path stays unchanged.
- **Your kernel reaches 40% of the Tensor Core peak. What limits it? (Shared-memory bandwidth, too few warps in flight, no double buffering, the epilogue.)** Test one cause at a time. If the time barely changes when you skip the global loads, the limit is on chip: shared-memory reads per `mma`, or too few warps ready to issue. If it drops, prefetch the next tile while computing. Larger register tiles reduce loads per FLOP, and a slow epilogue shows up when `K` is small.
