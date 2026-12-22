#include <cuda_runtime.h>
#include <cstdint>

// The 8 bits of the E4M3 number nearest to v; ties go to the even one, large values to +-448.
__device__ uint8_t to_e4m3(float v) {
    unsigned bits = __float_as_uint(v);
    unsigned sign = (bits >> 24) & 0x80u;
    float a = fabsf(v);
    unsigned code;
    if (a >= 448.0f) {
        code = 0x7E;                                             // saturate: 0x7F would be NaN
    } else if (a < 0.015625f) {
        code = (unsigned)rintf(a * 512.0f);                      // below 2^-6 the steps are all 2^-9
    } else {
        bits &= 0x7FFFFFFFu;
        bits += 0x7FFFFu + ((bits >> 20) & 1u);                  // round the 20 dropped bits, ties to even
        code = (bits >> 20) - ((127u - 7u) << 3);                // exponent bias 127 -> 7
    }
    return (uint8_t)(sign | code);
}

__global__ void quantize_kernel(const float* X, float scale, uint8_t* Y, int N) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, wide = N / 4;
    if (t < wide) {                                              // 16 bytes in, 4 bytes out
        float4 x = ((const float4*)X)[t];
        ((uchar4*)Y)[t] = make_uchar4(to_e4m3(x.x * scale), to_e4m3(x.y * scale), to_e4m3(x.z * scale), to_e4m3(x.w * scale));
    } else {
        int i = 4 * wide + (t - wide);                           // the last 0 to 3 elements, one per thread
        if (i < N) Y[i] = to_e4m3(X[i] * scale);
    }
}

extern "C" void solve(const float* X, float scale, uint8_t* Y, int N) {
    int items = N / 4 + N % 4;
    quantize_kernel<<<(items + 255) / 256, 256>>>(X, scale, Y, N);
    cudaDeviceSynchronize();
}
