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

#### What it costs
`2 · length · d` floats are read per conversation, once each. With 4 FLOPs per pair of floats, this is limited by memory. The benchmark has
256 conversations of 512 to 2048 tokens, about 160 MiB. On a Jetson Orin it takes 8.4 ms, 2.4 times faster than
`scaled_dot_product_attention` with a mask, which also computes scores for the slots that are not in use.

It reaches about a third of the copy bandwidth there. The blocks with long conversations finish last, and each lane loads one float
at a time. Both are the next things to improve.

#### Pitfalls
- Adding the warps' `acc` without rescaling. Each one is relative to a different maximum.
- Computing the scores of unused slots and hiding them with a mask: correct, but it reads memory for nothing.
- Returning early from threads with `c >= d` before the last barrier. Here the return is after it.

#### Follow-up answers

- **Why is prefill limited by arithmetic and decoding by memory?** In prefill, all tokens of the prompt are queries, so one loaded key serves thousands of them. In decoding, a loaded key serves one query and is used for one multiply-add. The arithmetic per byte differs by the number of queries.
- **The lengths differ a lot between conversations. What does that do to your kernel, and how would you fix it?** The time is set by the longest conversation, since one block handles it alone. Cut every conversation into chunks of, say, 256 keys and launch one block per chunk. A second small kernel merges the chunks with the same rule as the warps.
- **How large is the KV cache of a model with 32 layers, 32 heads of size 128 and 8K tokens, in FP16? Name two ways to make it smaller.** `32 × 32 × 128 × 8192 × 2 (K and V) × 2 bytes` is 4 GiB for each conversation. Grouped-query attention lets several heads share one set of keys and values. Quantizing the cache to 8 or 4 bits, or dropping tokens outside a sliding window, also shrinks it.
