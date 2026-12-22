#### The idea
Write each kernel once with plain sizes, give it a small host function that launches it, and let `solve` read like the formula. The
matmul and the attention are the tiled versions from their own exercises, and everything else is a few lines.

#### A solution
```cuda
// ---- matmul: register tiles, as in `matmul` ----
#define MM_SIDE 16       // MM_SIDE x MM_SIDE threads
#define R 4              // each thread owns R x R outputs
#define MT (MM_SIDE * R)    // so a block owns MT x MT = 64 x 64 outputs
#define KT 32            // and stages KT values of k at a time

__global__ void matmul_registers(const float* A, const float* B, float* C, int M, int N, int K) {
    // For each k: the 64 values of A's tile column and of B's tile row, four per thread.
    __shared__ float4 As[KT][MM_SIDE], Bs[KT][MM_SIDE];
    float* as = (float*)As, * bs = (float*)Bs;
    const int m0 = blockIdx.y * MT, n0 = blockIdx.x * MT, t = threadIdx.y * MM_SIDE + threadIdx.x;
    float c[R][R] = {};
    for (int k0 = 0; k0 < K; k0 += KT) {
        for (int e = t; e < MT * KT; e += MM_SIDE * MM_SIDE) {              // both loads run along rows
            int m = e / KT, k = e % KT;
            as[k * MT + m] = (m0 + m < M && k0 + k < K) ? A[(size_t)(m0 + m) * K + k0 + k] : 0.0f;
            int kb = e / MT, n = e % MT;
            bs[kb * MT + n] = (k0 + kb < K && n0 + n < N) ? B[(size_t)(k0 + kb) * N + n0 + n] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < KT; ++k) {                               // 2 loads for 16 multiply-adds
            float4 a = As[k][threadIdx.y], b = Bs[k][threadIdx.x];
            c[0][0] += a.x * b.x; c[0][1] += a.x * b.y; c[0][2] += a.x * b.z; c[0][3] += a.x * b.w;
            c[1][0] += a.y * b.x; c[1][1] += a.y * b.y; c[1][2] += a.y * b.z; c[1][3] += a.y * b.w;
            c[2][0] += a.z * b.x; c[2][1] += a.z * b.y; c[2][2] += a.z * b.z; c[2][3] += a.z * b.w;
            c[3][0] += a.w * b.x; c[3][1] += a.w * b.y; c[3][2] += a.w * b.z; c[3][3] += a.w * b.w;
        }
        __syncthreads();
    }
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < R; ++j) {
            int m = m0 + threadIdx.y * R + i, n = n0 + threadIdx.x * R + j;
            if (m < M && n < N) C[(size_t)m * N + n] = c[i][j];
        }
}

// ---- causal attention on tiles, as in `attention` and `causal_attention` ----
#define SIDE 8             // SIDE x SIDE threads
#define TILE (4 * SIDE)    // a block owns 32 queries and takes 32 keys at a time

// Eight neighbouring threads share the same four queries: combine their values.
__device__ float max8(float v) { for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); return v; }
__device__ float sum8(float v) { for (int o = 4; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }

// Stage 32 rows of a matrix. by_column: each column's 32 values become neighbours, for the score loop.
template <int D> __device__ void stage(float* dst, const float* src, int row0, int rows, int stride, int d, bool by_column) {
    for (int e = threadIdx.y * SIDE + threadIdx.x; e < TILE * D; e += SIDE * SIDE) {
        int r = e / D, c = e % D;
        float v = (row0 + r < rows && c < d) ? src[(size_t)(row0 + r) * stride + c] : 0.0f;
        dst[by_column ? c * TILE + r : e] = v;
    }
}

template <int D>
__global__ void flash_kernel(const float* Q, const float* K, const float* V, float* O, int L, int H, int d) {
    __shared__ float4 Qs[D][SIDE], KV[D][SIDE], Ps[TILE][SIDE];
    const int stride = H * d, head = blockIdx.y * d;                 // head h is columns h * d ... of every row
    Q += head; K += head; V += head; O += head;
    const int q0 = blockIdx.x * TILE, ty = threadIdx.y, tx = threadIdx.x;
    const float scale = rsqrtf((float)d);
    constexpr int COLS = D / SIDE;                                   // output columns per thread
    float m[4], l[4] = {}, acc[4][COLS] = {};
    for (int i = 0; i < 4; ++i) m[i] = -INFINITY;
    stage<D>((float*)Qs, Q, q0, L, stride, d, true);

    for (int j0 = 0; j0 <= q0; j0 += TILE)                            // later tiles are all masked
    {
        stage<D>((float*)KV, K, j0, L, stride, d, true);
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
                s[i][j] = j0 + tx * 4 + j <= q0 + ty * 4 + i ? s[i][j] * scale : -INFINITY;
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
        stage<D>((float*)KV, V, j0, L, stride, d, false);                    // so their memory can hold the values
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
            if (row < L && col < d) O[(size_t)row * stride + col] = acc[i][c] / l[i];
        }
}

// ---- the small kernels ----
__device__ float warp_allsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// One block of 128 threads per token.
__global__ void rms_norm_kernel(const float* X, const float* weight, float* Y, int D) {
    __shared__ float part[4];
    const float* x = X + (size_t)blockIdx.x * D;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) sum += x[c] * x[c];
    sum = warp_allsum(sum);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = sum;
    __syncthreads();
    float r = rsqrtf((part[0] + part[1] + part[2] + part[3]) / D + 1e-5f);
    for (int c = threadIdx.x; c < D; c += blockDim.x) Y[(size_t)blockIdx.x * D + c] = x[c] * r * weight[c];
}

// Rotates every head of every token in place.
__global__ void rope_kernel(float* X, const float* cosT, const float* sinT, int T, int H, int d) {
    int half = d / 2, n = T * H * half, idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int i = idx % half, th = idx / half, t = th / H;             // th = token * H + head
    float* x = X + (size_t)th * d + i;
    float a = x[0], b = x[half], c = cosT[t * half + i], s = sinT[t * half + i];
    x[0] = a * c - b * s;
    x[half] = b * c + a * s;
}

__global__ void silu_mul_kernel(float* G, const float* U, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) G[i] = G[i] / (1.0f + expf(-G[i])) * U[i];
}

__global__ void add_kernel(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

static int blocks_for(int n) { return (n + 255) / 256; }

static void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threads(MM_SIDE, MM_SIDE), blocks((N + MT - 1) / MT, (M + MT - 1) / MT);
    matmul_registers<<<blocks, threads>>>(A, B, C, M, N, K);
}

static void attention(const float* Q, const float* K, const float* V, float* O, int T, int H, int d) {
    dim3 threads(SIDE, SIDE), blocks((T + TILE - 1) / TILE, H);
    if (d <= 32) flash_kernel<32><<<blocks, threads>>>(Q, K, V, O, T, H, d);
    else if (d <= 64) flash_kernel<64><<<blocks, threads>>>(Q, K, V, O, T, H, d);
    else flash_kernel<128><<<blocks, threads>>>(Q, K, V, O, T, H, d);
}

extern "C" void solve(const float* x, const float* norm1, const float* norm2, const float* Wq, const float* Wk,
                      const float* Wv, const float* Wo, const float* Wg, const float* Wu, const float* Wd,
                      const float* cos, const float* sin, float* y, int T, int D, int H, int F) {
    const size_t td = (size_t)T * D, tf = (size_t)T * F;
    const int d = D / H, pairs = T * H * (d / 2);
    float* buffer;                                               // one allocation, cut into pieces
    cudaMalloc(&buffer, (5 * td + 2 * tf) * sizeof(float));
    float *n = buffer, *q = n + td, *k = q + td, *v = k + td, *h = v + td, *g = h + td, *u = g + tf;

    // h = x + attention(norm(x)) @ Wo
    rms_norm_kernel<<<T, 128>>>(x, norm1, n, D);
    matmul(n, Wq, q, T, D, D);
    matmul(n, Wk, k, T, D, D);
    matmul(n, Wv, v, T, D, D);
    rope_kernel<<<blocks_for(pairs), 256>>>(q, cos, sin, T, H, d);
    rope_kernel<<<blocks_for(pairs), 256>>>(k, cos, sin, T, H, d);
    attention(q, k, v, n, T, H, d);                              // n is free again: it holds the heads' outputs
    matmul(n, Wo, h, T, D, D);
    add_kernel<<<blocks_for(td), 256>>>(x, h, h, td);

    // y = h + (silu(norm(h) @ Wg) * (norm(h) @ Wu)) @ Wd
    rms_norm_kernel<<<T, 128>>>(h, norm2, n, D);
    matmul(n, Wg, g, T, F, D);
    matmul(n, Wu, u, T, F, D);
    silu_mul_kernel<<<blocks_for(tf), 256>>>(g, u, tf);
    matmul(g, Wd, q, T, D, F);
    add_kernel<<<blocks_for(td), 256>>>(h, q, y, td);
    cudaDeviceSynchronize();
    cudaFree(buffer);
}
```

#### What it costs
For the benchmark, in multiply-adds:

| Part | Count | Share |
|---|---|---|
| four products with `D × D` weights | `4 · T · D²` = 2.4 billion | 30% |
| three products with `D × F` weights | `3 · T · D · F` = 4.8 billion | 60% |
| attention scores and weighted sums | `T² · D` = 0.8 billion | 10% |

On a Jetson Orin this layer takes about 54 ms, and PyTorch takes 44 ms. The matmul decides nearly everything, so the fastest way to
pass PyTorch is a faster `matmul`.

#### Pitfalls
- Using `d` as the distance between rows in the attention, when the heads of a token are interleaved.
- Rotating `v` as well. Only `q` and `k` are rotated.
- Adding the result to the normalized input. The addition uses `x` and `h`, before the RMSNorm.
- One `cudaMalloc` for each step, or a synchronization after every kernel.

#### Follow-up answers

- **For the benchmark sizes, how do the multiply-adds split between attention weights, attention scores and SwiGLU?** About 30, 10 and 60 percent, as in the table. SwiGLU is the largest part, although attention gets most of the attention.
- **Which part grows fastest when `T` doubles?** The scores: they grow with `T²`, and all the products only with `T`. The two are equal when `T · D` equals `4 · D² + 3 · D · F`, which is at about 9,200 tokens for these sizes.
- **What would you change first to use this layer for generating one token at a time?** Keep `k` and `v` of all earlier tokens in a cache, and run the layer with `T = 1` for the new token. The attention becomes `decode_attention`. The products become matrix-vector products, which are limited by memory, so the next step is smaller weights, as in `int8_matvec` and `int4_matvec`.
