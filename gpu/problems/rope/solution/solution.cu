#include <cuda_runtime.h>
__global__ void rope_kernel(const float* X, const float* cosT, const float* sinT, float* Y,
                            int T, int H, int D) {
    int half = D / 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * H * half) return;
    int i = idx % half;
    size_t th = idx / half;                    // token * H + head
    int t = th / H;
    const float* x = X + th * D;
    float a = x[i], b = x[i + half];
    float c = cosT[(size_t)t * half + i], s = sinT[(size_t)t * half + i];
    Y[th * D + i] = a * c - b * s;
    Y[th * D + i + half] = b * c + a * s;
}

extern "C" void solve(const float* X, const float* cos, const float* sin, float* Y, int T, int H, int D) {
    size_t pairs = (size_t)T * H * (D / 2);
    rope_kernel<<<(pairs + 255) / 256, 256>>>(X, cos, sin, Y, T, H, D);
    cudaDeviceSynchronize();
}
