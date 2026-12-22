#### The idea
The `attention` kernel per head, with query `i` stopping at key `i`. The benchmark rewards skipping the masked half
entirely rather than computing scores and setting them to −∞: about half the FLOPs disappear.

#### A solution
Reuse the warp-per-row kernel from `attention` with two changes: a head index from `blockIdx.y` that offsets all four
arrays, and a key loop that stops at the query's own row.

```cuda
// One warp per query row, as in `attention` (d <= 128); grid = (ceil(L / 4), H), 4 warps per block.
__device__ float warp_allsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__global__ void causal_kernel(const float* Q, const float* K, const float* V, float* O, int H, int L, int d) {
    int h = blockIdx.y;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= L) return;
    const float* Qh = Q + (size_t)h * L * d; const float* Kh = K + (size_t)h * L * d;
    const float* Vh = V + (size_t)h * L * d; float* Oh = O + (size_t)h * L * d;
    const float* q = Qh + (size_t)row * d;
    float scale = rsqrtf((float)d), m = -INFINITY, l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j <= row; ++j) {
        const float* k = Kh + (size_t)j * d;
        float s = 0.0f;
        for (int c = lane; c < d; c += 32) s += q[c] * k[c];
        s = warp_allsum(s) * scale;
        float m_new = fmaxf(m, s), alpha = expf(m - m_new), p = expf(s - m_new);
        l = l * alpha + p;
        for (int t = 0, c = lane; c < d; ++t, c += 32) acc[t] = acc[t] * alpha + p * Vh[(size_t)j * d + c];
        m = m_new;
    }
    for (int t = 0, c = lane; c < d; ++t, c += 32) Oh[(size_t)row * d + c] = acc[t] / l;
}
extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int H, int L, int d) {
    causal_kernel<<<dim3((L + 3) / 4, H), 128>>>(Q, K, V, O, H, L, d); cudaDeviceSynchronize();
}
```
Row 0 sees only itself, so `O[0] = V[0]`, a quick check of your indexing.

In a tiled (flash) version, a query tile `[i0, i0 + Bq)` visits key tiles `[j0, j0 + Bk)` with `j0 <= i0 + Bq − 1`:
tiles fully below the diagonal need no mask, the diagonal tile needs a per-element mask, and tiles above are
skipped. Launch the *last* query tiles first: they have the most work, and the GPU fills in with short ones at the
end (FlashAttention-2 does this).

#### A faster version
The tiled kernel of `attention` with a head index, a loop that stops at the diagonal, and a mask inside the last tile. On a
Jetson Orin it takes about 31 ms against 173 ms for the kernel above, and it beats PyTorch's FP32 attention there.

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
__global__ void flash_kernel(const float* Q, const float* K, const float* V, float* O, int L, int d) {
    __shared__ float4 Qs[D][SIDE], KV[D][SIDE], Ps[TILE][SIDE];
    const size_t head = (size_t)blockIdx.y * L * d;                  // one block per (query tile, head)
    Q += head; K += head; V += head; O += head;
    const int q0 = blockIdx.x * TILE, ty = threadIdx.y, tx = threadIdx.x;
    const float scale = rsqrtf((float)d);
    constexpr int COLS = D / SIDE;                                   // output columns per thread
    float m[4], l[4] = {}, acc[4][COLS] = {};
    for (int i = 0; i < 4; ++i) m[i] = -INFINITY;
    stage<D>((float*)Qs, Q, q0, L, d, true);

    for (int j0 = 0; j0 <= q0; j0 += TILE)                            // later tiles are all masked
    {
        stage<D>((float*)KV, K, j0, L, d, true);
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
        stage<D>((float*)KV, V, j0, L, d, false);                    // so their memory can hold the values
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
            if (row < L && col < d) O[(size_t)row * d + col] = acc[i][c] / l[i];
        }
}

extern "C" void solve(const float* Q, const float* K, const float* V, float* O, int H, int L, int d) {
    dim3 threads(SIDE, SIDE), blocks((L + TILE - 1) / TILE, H);
    if (d <= 32) flash_kernel<32><<<blocks, threads>>>(Q, K, V, O, L, d);
    else if (d <= 64) flash_kernel<64><<<blocks, threads>>>(Q, K, V, O, L, d);
    else flash_kernel<128><<<blocks, threads>>>(Q, K, V, O, L, d);
    cudaDeviceSynchronize();
}
```

#### What it costs
`2HL²d` FLOPs, half of the unmasked version. Per head, the minimum traffic is `16Ld` bytes; with `L` in the
thousands the kernel is compute-bound when tiled and memory-bound in the simple warp form.

#### Pitfalls
- Off by one at the diagonal: the mask is `j > i`, so each token attends to itself.
- Mixing up the head offset: row `i` of head `h` is at `(h * L + i) * d`.
- Masking with a large negative number and then subtracting the max: fine; masking *before* scaling with `-1e9` in
  FP16 overflows. Skipping masked keys avoids the question.

#### Follow-up answers

- **Which key blocks can a query block skip, and how much work does that save?** Every key tile that starts after the query tile's last row. Over the whole sequence that is close to half of all tiles, so nearly half of the FLOPs and of the key and value loads.
- **How do you mask inside the diagonal tile, and what must a fully masked row produce?** Set scores with `j > i` to `-inf` before the max and the exponential, so they contribute exactly 0. In causal attention each row sees at least itself. If padding can mask a whole row, its sum is 0 and `acc / l` is NaN, so define the output for that case, usually zeros.
- **How does decoding with a KV cache change the shape of this problem?** One new query attends to all cached keys, so there is no triangle, no mask and no tile of queries to share the keys: the work is two matrix-vector products over the cache. The kernel becomes memory-bound, and its cost is the size of the cache.
