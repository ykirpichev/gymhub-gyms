// GPU_GYM_STARTER
#include <cuda_runtime.h>

// X is N x C x H x W and Y is N x H x W x C, both flat and row-major.
// Y[((n * H + h) * W + w) * C + c] = X[((n * C + c) * H + h) * W + w]
__global__ void nchw_to_nhwc_kernel(const float* X, float* Y, int N, int C, int H, int W) {
    size_t o = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // flat index into Y
    if (o < (size_t)N * C * H * W) {
    }
}

extern "C" void solve(const float* X, float* Y, int N, int C, int H, int W) {
    size_t total = (size_t)N * C * H * W;
    int threads = 256;
    unsigned blocks = (unsigned)((total + threads - 1) / threads);
    nchw_to_nhwc_kernel<<<blocks, threads>>>(X, Y, N, C, H, W);
    cudaDeviceSynchronize();
}
