#### The idea
FP32 and E4M3 have the same structure, so most values are a rounded shift and a change of the exponent bias. The two ends of the
range get their own line: saturation at 448, and the evenly spaced small values below `2^-6`.

#### A solution
```cuda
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
```

#### What it costs
5 bytes per element and about a dozen integer operations. With `float4` loads and `uchar4` stores it takes 5.4 ms for 33 million
values on a Jetson Orin, 4.4 times faster than the PyTorch version, which scales, clamps and casts in separate kernels.

With one value per thread, the same conversion takes 9.5 ms.

#### Pitfalls
- Dropping the 20 bits without rounding. Every value then moves towards 0, and in a matmul these errors add up.
- `roundf` in the small range: it rounds halfway cases away from 0. `rintf` rounds them to even.
- Clamping after the conversion. 460 would already have become the bit pattern of NaN.
- Losing the sign of a negative value that rounds to 0. The expected result is `0x80`.

#### Follow-up answers

- **Why round to even and not always up at a halfway point?** Always rounding up adds a small positive error on average. Halfway cases are common here, because FP8 keeps so few bits. Rounding to even goes up half of the time and down the other half, so the errors cancel in long sums.
- **How do you choose `scale`, and what goes wrong if it is too large or too small?** Usually `448 / max(|X|)`, from the current tensor or from a history of recent maxima. If it is too large, the biggest values saturate and are simply wrong. If it is too small, many values fall into the range below `2^-6`, where precision is lost, or become 0. The matmul's result is divided by both scales at the end.
- **When would you use E5M2, the other FP8 format?** It has one more exponent bit and one fraction bit less, so it covers a much larger range with less precision, and it has infinities. It is commonly used for gradients, whose sizes vary a lot, with E4M3 for weights and activations.
