#### The idea
Flash attention is two GEMMs with a softmax between them. With FP16 data both GEMMs can run on Tensor Cores; the
running max, the running sum and the accumulator stay in FP32. The kernel never builds the `T × T` matrix and never
loads a key tile above the diagonal.

#### A solution
A baseline that passes: one warp per 16 query rows, the scores on Tensor Cores, the softmax state and the output
accumulator in shared memory, `P V` in plain FP32.

```cuda
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
using namespace nvcuda;

#define MAX_D 128

// One block = one warp = 16 query rows of one group. grid = (T / 16, G).
__global__ void attention_kernel(const __half* Q, const __half* K, const __half* V, __half* O,
                                 int G, int T, int d) {
    __shared__ float S[16][16];          // scores, then probabilities, of the current key tile
    __shared__ float acc[16][MAX_D];     // unnormalized output rows
    __shared__ float m[16], l[16], alpha[16];

    int lane = threadIdx.x;
    int g = blockIdx.y;
    int i0 = (gridDim.x - 1 - blockIdx.x) * 16;      // longest query tiles first
    const __half* Qg = Q + (size_t)g * T * d;
    const __half* Kg = K + (size_t)g * T * d;
    const __half* Vg = V + (size_t)g * T * d;
    float scale = rsqrtf((float)d);

    for (int e = lane; e < 16 * d; e += 32) acc[e / d][e % d] = 0.0f;
    if (lane < 16) { m[lane] = -INFINITY; l[lane] = 0.0f; }
    __syncwarp();

    for (int j0 = 0; j0 <= i0; j0 += 16) {           // key tiles up to the diagonal one
        // 1. S = Q_tile * K_tile^T on Tensor Cores, FP32 accumulator.
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
        wmma::fill_fragment(s, 0.0f);
        for (int k = 0; k < d; k += 16) {
            wmma::load_matrix_sync(a, Qg + (size_t)i0 * d + k, d);
            wmma::load_matrix_sync(b, Kg + (size_t)j0 * d + k, d);   // B[k][j] = K[j][k]
            wmma::mma_sync(s, a, b, s);
        }
        wmma::store_matrix_sync(&S[0][0], s, 16, wmma::mem_row_major);
        __syncwarp();

        // 2. Online softmax, one lane per query row, all in FP32.
        if (lane < 16) {
            int r = lane;
            float tile_max = -INFINITY;
            for (int c = 0; c < 16; c++) {
                float v = (j0 + c <= i0 + r) ? S[r][c] * scale : -INFINITY;
                S[r][c] = v;
                tile_max = fmaxf(tile_max, v);
            }
            float m_new = fmaxf(m[r], tile_max);     // finite: key j0 <= i0 is always visible
            float sum = 0.0f;
            for (int c = 0; c < 16; c++) {
                float p = expf(S[r][c] - m_new);     // exp(-inf) = 0 for masked keys
                S[r][c] = p;
                sum += p;
            }
            alpha[r] = expf(m[r] - m_new);           // 0 on the first tile, 1 when the max did not move
            l[r] = l[r] * alpha[r] + sum;
            m[r] = m_new;
        }
        __syncwarp();

        // 3. acc = acc * alpha + P * V_tile. Lane x owns output columns x, x + 32, ...
        for (int col = lane; col < d; col += 32) {
            float v[16];
            for (int c = 0; c < 16; c++) v[c] = __half2float(Vg[(size_t)(j0 + c) * d + col]);
            for (int r = 0; r < 16; r++) {
                float t = acc[r][col] * alpha[r];
                for (int c = 0; c < 16; c++) t += S[r][c] * v[c];
                acc[r][col] = t;
            }
        }
        __syncwarp();
    }

    for (int e = lane; e < 16 * d; e += 32) {
        int r = e / d, col = e % d;
        O[((size_t)g * T + i0 + r) * d + col] = __float2half(acc[r][col] / l[r]);
    }
}

extern "C" void solve(const __half* Q, const __half* K, const __half* V, __half* O, int G, int T, int d) {
    dim3 blocks(T / 16, G);
    attention_kernel<<<blocks, 32>>>(Q, K, V, O, G, T, d);
    cudaDeviceSynchronize();
}
```

#### A faster version
Two changes, still with one warp per 16 query rows. `P V` moves to Tensor Cores: the probability tile is converted to FP16
in shared memory and the output accumulator lives in FP32 fragments. The rescale becomes lazy: when no row of the tile met a
new maximum, `alpha` is 1 everywhere and the accumulators stay in registers. That is the common case after the first few key
tiles. The kernel is a template on `d / 16`, so every loop over fragments has a constant length and unrolls.

```cuda
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
using namespace nvcuda;

typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> Acc;

// One block = one warp = 16 query rows of one group. SLICES = d / 16. grid = (T / 16, G).
template <int SLICES>
__global__ void attention_kernel(const __half* Q, const __half* K, const __half* V, __half* O, int T) {
    const int d = SLICES * 16;
    __shared__ __align__(16) float S[16][16];    // scores of the current key tile; later, scratch for the output
    __shared__ __align__(16) __half P[16][16];   // probabilities of the current key tile

    int lane = threadIdx.x, r = lane % 16;
    int i0 = (gridDim.x - 1 - blockIdx.x) * 16;                  // longest query tiles first
    size_t group = (size_t)blockIdx.y * T;
    const __half* q = Q + (group + i0) * d;
    float scale = rsqrtf((float)d), m = -INFINITY, l = 0.0f;     // lanes r and r + 16 both keep row r's state

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[SLICES], p;
    Acc acc[SLICES];                                             // 16 x d unnormalized outputs, in registers
#pragma unroll
    for (int s = 0; s < SLICES; ++s) {
        wmma::load_matrix_sync(qf[s], q + 16 * s, d);            // the query tile is loaded once
        wmma::fill_fragment(acc[s], 0.0f);
    }

    for (int j0 = 0; j0 <= i0; j0 += 16) {                       // key tiles up to the diagonal one
        // 1. Scores on Tensor Cores.
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k;
        Acc sf;
        wmma::fill_fragment(sf, 0.0f);
#pragma unroll
        for (int s = 0; s < SLICES; ++s) {
            wmma::load_matrix_sync(k, K + (group + j0) * d + 16 * s, d);
            wmma::mma_sync(sf, qf[s], k, sf);
        }
        wmma::store_matrix_sync(&S[0][0], sf, 16, wmma::mem_row_major);
        __syncwarp();

        // 2. Online softmax in FP32. Lanes r and r + 16 each hold half of row r.
        float v[8], top = m;
        int c0 = (lane / 16) * 8;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            v[c] = j0 + c0 + c <= i0 + r ? S[r][c0 + c] * scale : -INFINITY;
            top = fmaxf(top, v[c]);
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 16));
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float e = expf(v[c] - top);                          // exp(-inf) = 0 for masked keys
            P[r][c0 + c] = __float2half(e);
            sum += e;
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 16);
        float a = expf(m - top);                                 // 1 when row r's maximum did not move
        l = l * a + sum;
        m = top;

        // 3. Rescale the accumulators, only on the rare steps where some row met a new maximum.
        if (__any_sync(0xffffffff, a != 1.0f) && j0 > 0) {
#pragma unroll
            for (int s = 0; s < SLICES; ++s) {
                wmma::store_matrix_sync(&S[0][0], acc[s], 16, wmma::mem_row_major);
                __syncwarp();
#pragma unroll
                for (int c = 0; c < 8; ++c) S[r][c0 + c] *= a;
                __syncwarp();
                wmma::load_matrix_sync(acc[s], &S[0][0], 16, wmma::mem_row_major);
                __syncwarp();
            }
        }
        __syncwarp();

        // 4. acc += P V on Tensor Cores.
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
        wmma::load_matrix_sync(p, &P[0][0], 16);
#pragma unroll
        for (int s = 0; s < SLICES; ++s) {
            wmma::load_matrix_sync(vf, V + (group + j0) * d + 16 * s, d);
            wmma::mma_sync(acc[s], p, vf, acc[s]);
        }
        __syncwarp();
    }

    float inv = 1.0f / l;
#pragma unroll
    for (int s = 0; s < SLICES; ++s) {
        wmma::store_matrix_sync(&S[0][0], acc[s], 16, wmma::mem_row_major);
        __syncwarp();
        int c0 = (lane / 16) * 8;
#pragma unroll
        for (int c = 0; c < 8; ++c) O[(group + i0 + r) * d + 16 * s + c0 + c] = __float2half(S[r][c0 + c] * inv);
        __syncwarp();
    }
}

template <int SLICES>
static void launch(const __half* Q, const __half* K, const __half* V, __half* O, int G, int T, int d) {
    if (d == SLICES * 16) attention_kernel<SLICES><<<dim3(T / 16, G), 32>>>(Q, K, V, O, T);
    else if constexpr (SLICES < 8) launch<SLICES + 1>(Q, K, V, O, G, T, d);
}

extern "C" void solve(const __half* Q, const __half* K, const __half* V, __half* O, int G, int T, int d) {
    launch<1>(Q, K, V, O, G, T, d);          // d is a multiple of 16 up to 128: one kernel per size, loops unrolled
    cudaDeviceSynchronize();
}
```

#### What it costs
`2GT²d` FLOPs over the unmasked half. In the baseline only half of them (the scores) run at Tensor Core rate; the
`P V` step is scalar FP32 from shared memory and dominates the time. The faster version runs both products there. On a Jetson Orin it
takes about two thirds of the baseline's time. The steps after it:

1. A block of four warps owning 64 query rows, with each `K` and `V` tile staged in shared memory once and read by
   all four: a quarter of the global loads.
2. With `mma.sync` written as inline PTX the position of every accumulator element in the warp is documented, and
   the rescale can be done in registers. This is what FlashAttention's CUTLASS kernels
   effectively do.

Per query tile the kernel reads `i0 + 16` key rows and as many value rows, `2 B` per element, against `4 T²` bytes
per group for a stored FP32 score matrix.

#### Pitfalls
- Scores in an FP16 accumulator fragment: `Q K` sums of magnitude 100 keep only about 0.06 of absolute precision,
  and `exp` turns that into a 6% error in a probability.
- A running sum `l` in FP16: after it reaches 2048 it cannot grow by less than 1.
- Masking after the exponential instead of before: `exp` of a masked score larger than the row maximum overflows
  first.
- Applying `alpha` to the accumulator with the *new* tile's product already added.
- Reading `S`, `alpha` or `l` without `__syncwarp()` after the lanes that wrote them.
- `d` larger than the shared accumulator: the tests keep `d ≤ 128`.

#### Follow-up answers

- **Why may `P` be rounded to FP16 while `l` may not?** `P` holds values between 0 and 1, and an FP16 rounding changes each by at most 1 part in 2048. `l` is a growing sum: in FP16, once it reaches 2048 it can no longer register an addition of 1, and the errors of thousands of steps add up in the divisor of the whole row.
- **How many bytes of global memory does the flash version read per query tile, compared with materializing `S`?** A tile of 16 query rows starting at `i0` reads `i0 + 16` rows of `K` and of `V`, `4d` bytes per key. Summed over a group that is about `T² · d / 8` bytes, 8 per `T²` at `d = 64`, but it comes mostly from L2, because `K` and `V` are small. A stored `S` moves at least `4T²` bytes out and `4T²` back, and does not fit in cache. Taller query tiles cut the flash reads in proportion.
- **With a KV cache during decoding, `T_q = 1`. Which of the two GEMMs is left, and is it still compute-bound?** Neither survives as a GEMM: `Q K^T` and `P V` both shrink to matrix-vector products over the cache, about 1 FLOP per byte. The kernel is memory-bound, and Tensor Cores do not help. That is why decoding cost is set by the size of the KV cache.
