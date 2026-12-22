#include <cuda_runtime.h>
#include <math.h>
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
