#include <cuda_runtime.h>

// Each thread writes 4 outputs. It walks once over the inputs that they need.
__global__ void conv1d_kernel(const float* A, const float* W, float* C, int N, int K) {
    int out = N - K + 1;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= out) return;
    if (i + 4 > out) {                               // the last few outputs, one by one
        for (; i < out; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i + k] * W[k];
            C[i] = acc;
        }
        return;
    }
    float a = A[i], b = A[i + 1], c = A[i + 2];
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (int k = 0; k < K; ++k) {
        float d = A[i + k + 3], w = W[k];            // one new input per step
        c0 += a * w; c1 += b * w; c2 += c * w; c3 += d * w;
        a = b; b = c; c = d;
    }
    *reinterpret_cast<float4*>(C + i) = make_float4(c0, c1, c2, c3);   // one 16-byte store
}

extern "C" void solve(const float* A, const float* W, float* C, int N, int K) {
    int out = N - K + 1;
    conv1d_kernel<<<(out + 1023) / 1024, 256>>>(A, W, C, N, K);
    cudaDeviceSynchronize();
}
