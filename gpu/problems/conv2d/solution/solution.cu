#include <cuda_runtime.h>

__constant__ float filt[15 * 15];                   // one read serves the whole warp

__global__ void conv2d_kernel(const float* A, float* C, int H, int W, int KH, int KW) {
    int OH = H - KH + 1, OW = W - KW + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= OH || j >= OW) return;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int u = 0; u < KH; ++u) {
        const float* row = A + (size_t)(i + u) * W;
        float a = row[j], b = row[min(j + 1, W - 1)], c = row[min(j + 2, W - 1)];
        for (int v = 0; v < KW; ++v) {
            float d = row[min(j + v + 3, W - 1)], f = filt[u * KW + v];
            c0 += a * f; c1 += b * f; c2 += c * f; c3 += d * f;
            a = b; b = c; c = d;
        }
    }
    float* out = C + (size_t)i * OW + j;
    out[0] = c0;
    if (j + 1 < OW) out[1] = c1;
    if (j + 2 < OW) out[2] = c2;
    if (j + 3 < OW) out[3] = c3;
}

extern "C" void solve(const float* A, const float* F, float* C, int H, int W, int KH, int KW) {
    cudaMemcpyToSymbol(filt, F, KH * KW * sizeof(float), 0, cudaMemcpyDeviceToDevice);
    dim3 threads(32, 8);
    dim3 blocks((W - KW + 1 + 127) / 128, (H - KH + 1 + 7) / 8);
    conv2d_kernel<<<blocks, threads>>>(A, C, H, W, KH, KW);
    cudaDeviceSynchronize();
}
