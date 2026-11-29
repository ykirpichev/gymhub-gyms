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

PyTorch: `O.copy_(torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True))` on the FP16 tensors
is the library version (it builds the full score matrix, in FP16 Tensor Core GEMMs). Converting to `float` first
matches the reference exactly.

Triton, the inner loop of one program that owns `BLOCK_N` query rows of group `g`:

```python
m_i = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
l_i = tl.zeros((BLOCK_N,), dtype=tl.float32)
acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
q = tl.load(q_ptr + base + offs_n[:, None] * d + offs_d[None, :])           # FP16
for start in range(0, (qt + 1) * BLOCK_N, BLOCK_M):
    offs_m = start + tl.arange(0, BLOCK_M)
    k = tl.load(k_ptr + base + offs_m[:, None] * d + offs_d[None, :])
    v = tl.load(v_ptr + base + offs_m[:, None] * d + offs_d[None, :])
    s = tl.dot(q, tl.trans(k)) * scale                                      # FP16 x FP16 -> FP32
    s = tl.where(offs_n[:, None] >= offs_m[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)                # second Tensor Core GEMM
    m_i = m_new
tl.store(o_ptr + base + offs_n[:, None] * d + offs_d[None, :], (acc / l_i[:, None]).to(tl.float16))
```

With `T` and `d` multiples of 16 and block sizes that divide them, no bounds masks are needed.

#### What it costs
`2GT²d` FLOPs over the unmasked half. In the baseline only half of them (the scores) run at Tensor Core rate; the
`P V` step is scalar FP32 from shared memory and dominates the time. The steps toward the gold tier:

1. `P V` on Tensor Cores: convert the probability tile to FP16 in shared memory, load it as `matrix_a`, and keep
   `d / 16` FP32 accumulator fragments in registers across the key loop.
2. Rescale lazily. `alpha[r]` is exactly 1 unless row `r` met a new maximum, which becomes rare after the first few
   key tiles. Only on those steps store the fragments, multiply the rows and load them back.
3. A block of four warps owning 64 query rows, with each `K` and `V` tile staged in shared memory once and read by
   all four: a quarter of the global loads.
4. With `mma.sync` written as inline PTX the position of every accumulator element in the warp is documented, and
   the rescale can be done in registers. This is what FlashAttention's CUTLASS and Triton-generated kernels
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
