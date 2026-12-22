#### The idea
Two correct designs:
1. **Three kernels:** `S = QKᵀ/√d` with your matmul, a row softmax, then `O = PV`. Simple, but `S` is `N × M`
   floats written once and read twice.
2. **Fused (flash):** never store `S`. Walk over the keys keeping a running max `m`, running sum `l` and an output
   accumulator per query row; when the max grows, rescale `l` and the accumulator by `exp(m_old − m_new)`.

A compact fused kernel gives each query row to one warp; each lane owns `d / 32` output columns (`d <= 128`).

#### A solution
```cuda
__device__ float warp_allsum(float v) {          // every lane gets the total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__global__ void attn_kernel(const float* Q, const float* K, const float* V, float* O, int N, int M, int d) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= N) return;
    const float* q = Q + (size_t)row * d;
    float scale = rsqrtf((float)d), m = -INFINITY, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < M; ++j) {
        const float* k = K + (size_t)j * d;
        float s = 0.0f;
        for (int c = lane; c < d; c += 32) s += q[c] * k[c];
        s = warp_allsum(s) * scale;
        float m_new = fmaxf(m, s), alpha = expf(m - m_new), p = expf(s - m_new);
        l = l * alpha + p;
        for (int t = 0, c = lane; c < d; ++t, c += 32) acc[t] = acc[t] * alpha + p * V[(size_t)j * d + c];
        m = m_new;
    }
    for (int t = 0, c = lane; c < d; ++t, c += 32) O[(size_t)row * d + c] = acc[t] / l;
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int N, int M, int d) {
    attn_kernel<<<(N + 3) / 4, 128>>>(Q, K, V, O, N, M, d);                      // 4 warps, so 4 queries, per block
    cudaDeviceSynchronize();
}
```

#### A faster version
This is flash attention with real tiles. A block of 8 × 8 threads owns 32 queries and walks over the keys 32 at a time. Both
products are register-tiled, 4 × 4 per thread, and the running maximum is updated once per tile of keys. On a Jetson Orin it
takes about 24 to 30 ms against about 180 ms for the kernel above.

```cuda
#define SIDE 8             // SIDE x SIDE threads
#define TILE (4 * SIDE)    // a block owns 32 queries and takes 32 keys at a time

// Eight neighbouring threads share the same four queries: combine their values.
__device__ float max8(float v) { for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); return v; }
__device__ float sum8(float v) { for (int o = 4; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }

// Stage 32 rows of a matrix. by_column: each column's 32 values become neighbours, for the score loop.
template <int D> __device__ void stage(float* dst, const float* src, int row0, int rows, int d, bool by_column) {
    for (int e = threadIdx.y * SIDE + threadIdx.x; e < TILE * D; e += SIDE * SIDE) {
        int r = e / D, c = e % D;
        float v = (row0 + r < rows && c < d) ? src[(size_t)(row0 + r) * d + c] : 0.0f;
        dst[by_column ? c * TILE + r : e] = v;
    }
}

template <int D>
__global__ void flash_kernel(const float* Q, const float* K, const float* V, float* O, int N, int M, int d) {
    __shared__ float4 Qs[D][SIDE], KV[D][SIDE], Ps[TILE][SIDE];
    const int q0 = blockIdx.x * TILE, ty = threadIdx.y, tx = threadIdx.x;
    const float scale = rsqrtf((float)d);
    constexpr int COLS = D / SIDE;                                   // output columns per thread
    float m[4], l[4] = {}, acc[4][COLS] = {};
    for (int i = 0; i < 4; ++i) m[i] = -INFINITY;
    stage<D>((float*)Qs, Q, q0, N, d, true);

    for (int j0 = 0; j0 < M; j0 += TILE) {
        stage<D>((float*)KV, K, j0, M, d, true);
        __syncthreads();
        float s[4][4] = {};                                          // 4 queries x 4 keys per thread
        for (int c = 0; c < D; ++c) {
            float4 q = Qs[c][ty], k = KV[c][tx];
            s[0][0] += q.x * k.x; s[0][1] += q.x * k.y; s[0][2] += q.x * k.z; s[0][3] += q.x * k.w;
            s[1][0] += q.y * k.x; s[1][1] += q.y * k.y; s[1][2] += q.y * k.z; s[1][3] += q.y * k.w;
            s[2][0] += q.z * k.x; s[2][1] += q.z * k.y; s[2][2] += q.z * k.z; s[2][3] += q.z * k.w;
            s[3][0] += q.w * k.x; s[3][1] += q.w * k.y; s[3][2] += q.w * k.z; s[3][3] += q.w * k.w;
        }
        for (int i = 0; i < 4; ++i) {                                // one online-softmax step per key TILE
            float top = -INFINITY, sum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                s[i][j] = j0 + tx * 4 + j < M ? s[i][j] * scale : -INFINITY;
                top = fmaxf(top, s[i][j]);
            }
            float m_new = fmaxf(m[i], max8(top)), alpha = expf(m[i] - m_new);
            for (int j = 0; j < 4; ++j) sum += s[i][j] = expf(s[i][j] - m_new);
            l[i] = l[i] * alpha + sum8(sum);
            m[i] = m_new;
            for (int c = 0; c < COLS; ++c) acc[i][c] *= alpha;
        }
        for (int j = 0; j < 4; ++j) Ps[tx * 4 + j][ty] = make_float4(s[0][j], s[1][j], s[2][j], s[3][j]);
        __syncthreads();                                             // everyone is done with the keys
        stage<D>((float*)KV, V, j0, M, d, false);                    // so their memory can hold the values
        __syncthreads();
        const float* v = (const float*)KV + tx * COLS;
        for (int j = 0; j < TILE; ++j, v += D) {
            float4 p = Ps[j][ty];
            for (int c = 0; c < COLS; c += 4) {
                float4 x = *(const float4*)(v + c);
                acc[0][c] += p.x * x.x; acc[0][c + 1] += p.x * x.y; acc[0][c + 2] += p.x * x.z; acc[0][c + 3] += p.x * x.w;
                acc[1][c] += p.y * x.x; acc[1][c + 1] += p.y * x.y; acc[1][c + 2] += p.y * x.z; acc[1][c + 3] += p.y * x.w;
                acc[2][c] += p.z * x.x; acc[2][c + 1] += p.z * x.y; acc[2][c + 2] += p.z * x.z; acc[2][c + 3] += p.z * x.w;
                acc[3][c] += p.w * x.x; acc[3][c + 1] += p.w * x.y; acc[3][c + 2] += p.w * x.z; acc[3][c + 3] += p.w * x.w;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        for (int c = 0; c < COLS; ++c) {
            int row = q0 + ty * 4 + i, col = tx * COLS + c;
            if (row < N && col < d) O[(size_t)row * d + col] = acc[i][c] / l[i];
        }
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int N, int M, int d) {
    dim3 threads(SIDE, SIDE);
    int blocks = (N + TILE - 1) / TILE;
    if (d <= 32) flash_kernel<32><<<blocks, threads>>>(Q, K, V, O, N, M, d);
    else if (d <= 64) flash_kernel<64><<<blocks, threads>>>(Q, K, V, O, N, M, d);
    else flash_kernel<128><<<blocks, threads>>>(Q, K, V, O, N, M, d);
    cudaDeviceSynchronize();
}
```

#### What it costs
`4Nd·M` FLOPs. The three-kernel version moves the `N × M` matrix through HBM three times; the fused one moves only
`Q, K, V, O`. The first, warp-per-row kernel still re-reads `K` and `V` once per query row (from L2, mostly). The second
one loads a *tile* of keys and values into shared memory once and lets a whole block of query rows use it. Production
FlashAttention kernels do the two small matmuls on Tensor Cores as well.

#### Pitfalls
- Rescaling `l` but not the accumulator (or the reverse) when the max changes.
- Starting `m` at 0 instead of `-INFINITY`: fine on random tests, but when every score is very negative,
  `exp(s - 0)` underflows to 0 and the row ends as `0 / 0`.
- TF32 Tensor Core matmuls: about 1e-3 off; the tolerance is 1e-4. Keep the products in FP32 FMAs.

#### Follow-up answers

- **What does the naive version write to HBM, and how large is it at 8K tokens?** The score matrix `S`, then the probabilities `P`, each `N × M` floats. At 8K tokens that is 256 MiB apiece, per head, while `Q`, `K`, `V` and `O` with `d = 64` are 2 MiB each.
- **Explain the running max, sum and output rescale.** For each query row, `m` is the largest score so far, `l` the sum of `exp(s - m)` and `acc` the sum of `exp(s - m) · v`. When a new score raises `m`, both sums were computed against the old max, so both are multiplied by `exp(m_old - m_new)`. The answer at the end is `acc / l`.
- **Which loop is parallel across blocks and which is sequential within one?** Query tiles are independent, so each block takes one and they run in parallel. Inside a block, the walk over key tiles is sequential, because each step updates the same `m`, `l` and accumulator.
