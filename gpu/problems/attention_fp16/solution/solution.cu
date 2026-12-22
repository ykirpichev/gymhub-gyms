#include <cuda_runtime.h>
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
