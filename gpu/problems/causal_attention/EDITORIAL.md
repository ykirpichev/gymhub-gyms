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

#### What it costs
`2HL²d` FLOPs, half of the unmasked version. Per head, the minimum traffic is `16Ld` bytes; with `L` in the
thousands the kernel is compute-bound when tiled and memory-bound in this simple warp form.

#### Pitfalls
- Off by one at the diagonal: the mask is `j > i`, so each token attends to itself.
- Mixing up the head offset: row `i` of head `h` is at `(h * L + i) * d`.
- Masking with a large negative number and then subtracting the max: fine; masking *before* scaling with `-1e9` in
  FP16 overflows. Skipping masked keys avoids the question.

#### Follow-up answers

- **Which key blocks can a query block skip, and how much work does that save?** Every key tile that starts after the query tile's last row. Over the whole sequence that is close to half of all tiles, so nearly half of the FLOPs and of the key and value loads.
- **How do you mask inside the diagonal tile, and what must a fully masked row produce?** Set scores with `j > i` to `-inf` before the max and the exponential, so they contribute exactly 0. In causal attention each row sees at least itself. If padding can mask a whole row, its sum is 0 and `acc / l` is NaN, so define the output for that case, usually zeros.
- **How does decoding with a KV cache change the shape of this problem?** One new query attends to all cached keys, so there is no triangle, no mask and no tile of queries to share the keys: the work is two matrix-vector products over the cache. The kernel becomes memory-bound, and its cost is the size of the cache.
