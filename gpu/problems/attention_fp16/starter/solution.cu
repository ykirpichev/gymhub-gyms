// GPU_GYM_STARTER
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mma.h>

// Q, K, V, O are G x T x d, FP16, row-major. For each group g and row i:
// O[g, i] = softmax over j <= i of (Q[g, i] . K[g, j] / sqrt(d)), applied to the rows V[g, j].
// Accumulate the scores, the softmax state and the output in FP32. T and d are multiples of 16, d <= 128.
__global__ void attention_fp16_kernel(const __half* Q, const __half* K, const __half* V, __half* O,
                                      int G, int T, int d) {
    int g = blockIdx.y;         // group
    int i0 = blockIdx.x * 16;   // first of this warp's 16 query rows
    if (g < G && i0 < T) {
    }
}

extern "C" void solve(const __half* Q, const __half* K, const __half* V, __half* O, int G, int T, int d) {
    dim3 blocks(T / 16, G);
    attention_fp16_kernel<<<blocks, 32>>>(Q, K, V, O, G, T, d);
    cudaDeviceSynchronize();
}
