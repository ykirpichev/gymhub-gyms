#include <cuda_runtime.h>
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
