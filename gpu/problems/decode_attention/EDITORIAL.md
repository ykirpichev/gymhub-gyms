#### The idea
One block per conversation, and 8 warps that share its keys. Each warp runs the one-pass softmax on every eighth key. At the end
the partial results are brought to the same maximum and added.

#### A solution
```cuda
#define WARPS 8

__device__ float warp_allsum(float v) {          // every lane gets the total
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// One block per sequence. Warp w takes keys w, w + 8, w + 16, ... and keeps its own m, l and acc.
// Lane c of a warp owns columns c, c + 32, ... of the key and of the output (d <= 128).
__global__ void decode_kernel(const float* q, const float* K, const float* V, const int* length, float* O, int L, int d) {
    __shared__ float ms[WARPS], ls[WARPS], accs[WARPS][128];
    int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, len = length[b];
    const float *keys = K + (size_t)b * L * d, *values = V + (size_t)b * L * d;
    float query[4] = {}, acc[4] = {}, m = -INFINITY, l = 0.0f, scale = rsqrtf((float)d);
    for (int t = 0, c = lane; c < d; ++t, c += 32) query[t] = q[(size_t)b * d + c];

    for (int j = warp; j < len; j += WARPS) {
        const float *k = keys + (size_t)j * d, *v = values + (size_t)j * d;
        float s = 0.0f;
        for (int t = 0, c = lane; c < d; ++t, c += 32) s += query[t] * k[c];
        s = warp_allsum(s) * scale;
        float m_new = fmaxf(m, s), alpha = expf(m - m_new), p = expf(s - m_new);
        l = l * alpha + p;
        for (int t = 0, c = lane; c < d; ++t, c += 32) acc[t] = acc[t] * alpha + p * v[c];
        m = m_new;
    }

    // Merge the warps' partial results: bring all of them to the largest maximum, then add.
    if (lane == 0) { ms[warp] = m; ls[warp] = l; }
    for (int t = 0, c = lane; c < d; ++t, c += 32) accs[warp][c] = acc[t];
    __syncthreads();
    int c = threadIdx.x;
    if (c >= d) return;                           // d <= 128: one thread per output column
    float top = -INFINITY, sum = 0.0f, out = 0.0f;
    for (int w = 0; w < WARPS; ++w) top = fmaxf(top, ms[w]);
    for (int w = 0; w < WARPS; ++w) {
        float f = expf(ms[w] - top);              // 0 for a warp that had no keys (m = -infinity)
        sum += ls[w] * f;
        out += accs[w][c] * f;
    }
    O[(size_t)b * d + c] = out / sum;
}

extern "C" void solve(const float* q, const float* K, const float* V, const int* length, float* O, int B, int L, int d) {
    decode_kernel<<<B, WARPS * 32>>>(q, K, V, length, O, L, d);
    cudaDeviceSynchronize();
}
```

#### A faster version
The same split, with more loads in flight: one `float4` load per lane covers a whole key, and each warp takes four keys and four
values per step. All eight loads are on their way before the first one is needed. On a Jetson Orin it takes 5.8 ms against
8.4 ms.

```cuda
#define WARPS 8
#define KEYS 4                                   // keys per warp and step

__device__ float4 warp_allsum(float4 v) {        // four sums at once; every lane gets the totals
    for (int o = 16; o > 0; o >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, o); v.y += __shfl_xor_sync(0xffffffff, v.y, o);
        v.z += __shfl_xor_sync(0xffffffff, v.z, o); v.w += __shfl_xor_sync(0xffffffff, v.w, o);
    }
    return v;
}
__device__ float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// Lane c owns columns 4c .. 4c + 3 (d <= 128). wide: d is a multiple of 4, so a row can be read as float4.
template <bool wide> __device__ float4 columns(const float* row, int c, int d) {
    if (4 * c >= d) return make_float4(0, 0, 0, 0);
    if (wide) return *(const float4*)(row + 4 * c);
    int i = 4 * c;
    return make_float4(row[i], i + 1 < d ? row[i + 1] : 0, i + 2 < d ? row[i + 2] : 0, i + 3 < d ? row[i + 3] : 0);
}

template <bool wide>
__global__ void decode_kernel(const float* q, const float* K, const float* V, const int* length, float* O, int L, int d) {
    __shared__ float ms[WARPS], ls[WARPS], accs[WARPS][128];
    int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, len = length[b];
    const float *keys = K + (size_t)b * L * d, *values = V + (size_t)b * L * d;
    const float scale = rsqrtf((float)d);
    float4 query = columns<wide>(q + (size_t)b * d, lane, d), acc = make_float4(0, 0, 0, 0);
    float m = -INFINITY, l = 0.0f;

    for (int j = warp * KEYS; j < len; j += WARPS * KEYS) {
        float4 k[KEYS], v[KEYS];
#pragma unroll
        for (int i = 0; i < KEYS; ++i) {         // eight loads on their way before the first one is needed
            bool used = j + i < len;
            k[i] = used ? columns<wide>(keys + (size_t)(j + i) * d, lane, d) : make_float4(0, 0, 0, 0);
            v[i] = used ? columns<wide>(values + (size_t)(j + i) * d, lane, d) : make_float4(0, 0, 0, 0);
        }
        float4 s4 = warp_allsum(make_float4(dot(query, k[0]), dot(query, k[1]), dot(query, k[2]), dot(query, k[3])));
        float s[KEYS] = {s4.x, s4.y, s4.z, s4.w}, top = m;
#pragma unroll
        for (int i = 0; i < KEYS; ++i) { s[i] = j + i < len ? s[i] * scale : -INFINITY; top = fmaxf(top, s[i]); }
        float alpha = expf(m - top);             // one rescale for four keys
        m = top;
        l *= alpha;
        acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
#pragma unroll
        for (int i = 0; i < KEYS; ++i) {
            float p = expf(s[i] - top);          // 0 for a slot that is not in use
            l += p;
            acc.x += p * v[i].x; acc.y += p * v[i].y; acc.z += p * v[i].z; acc.w += p * v[i].w;
        }
    }

    // Merge the warps' partial results: bring all of them to the largest maximum, then add.
    if (lane == 0) { ms[warp] = m; ls[warp] = l; }
    accs[warp][4 * lane] = acc.x; accs[warp][4 * lane + 1] = acc.y;
    accs[warp][4 * lane + 2] = acc.z; accs[warp][4 * lane + 3] = acc.w;
    __syncthreads();
    int c = threadIdx.x;
    if (c >= d) return;                          // d <= 128: one thread per output column
    float top = -INFINITY, sum = 0.0f, out = 0.0f;
    for (int w = 0; w < WARPS; ++w) top = fmaxf(top, ms[w]);
    for (int w = 0; w < WARPS; ++w) {
        float f = expf(ms[w] - top);             // 0 for a warp that had no keys (m = -infinity)
        sum += ls[w] * f;
        out += accs[w][c] * f;
    }
    O[(size_t)b * d + c] = out / sum;
}

extern "C" void solve(const float* q, const float* K, const float* V, const int* length, float* O, int B, int L, int d) {
    if (d % 4 == 0) decode_kernel<true><<<B, WARPS * 32>>>(q, K, V, length, O, L, d);
    else decode_kernel<false><<<B, WARPS * 32>>>(q, K, V, length, O, L, d);
    cudaDeviceSynchronize();
}
```

#### What it costs
`2 · length · d` floats are read per conversation, once each. With 4 FLOPs per pair of floats, this is limited by memory. The benchmark has
256 conversations of 512 to 2048 tokens, about 160 MiB. On a Jetson Orin the first version takes 8.4 ms, 2.4 times faster than
`scaled_dot_product_attention` with a mask, which also computes scores for the slots that are not in use.

It reaches about a third of the copy bandwidth there, and the faster version about half. What is left is mostly the uneven
lengths: the blocks with long conversations finish last.

#### Pitfalls
- Adding the warps' `acc` without rescaling. Each one is relative to a different maximum.
- Computing the scores of unused slots and hiding them with a mask: correct, but it reads memory for nothing.
- Returning early from threads with `c >= d` before the last barrier. Here the return is after it.

#### Follow-up answers

- **Why is prefill limited by arithmetic and decoding by memory?** In prefill, all tokens of the prompt are queries, so one loaded key serves thousands of them. In decoding, a loaded key serves one query and is used for one multiply-add. The arithmetic per byte differs by the number of queries.
- **The lengths differ a lot between conversations. What does that do to your kernel, and how would you fix it?** The time is set by the longest conversation, since one block handles it alone. Cut every conversation into chunks of, say, 256 keys and launch one block per chunk. A second small kernel merges the chunks with the same rule as the warps.
- **How large is the KV cache of a model with 32 layers, 32 heads of size 128 and 8K tokens, in FP16? Name two ways to make it smaller.** `32 × 32 × 128 × 8192 × 2 (K and V) × 2 bytes` is 4 GiB for each conversation. Grouped-query attention lets several heads share one set of keys and values. Quantizing the cache to 8 or 4 bits, or dropping tokens outside a sliding window, also shrinks it.
