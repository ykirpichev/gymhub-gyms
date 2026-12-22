#include <cuda_runtime.h>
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
