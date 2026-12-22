#include <cuda_runtime.h>

// X is N x C x H x W and Y is N x H x W x C, both flat and row-major.
// Y[((n * H + h) * W + w) * C + c] = X[((n * C + c) * H + h) * W + w]
__global__ void nchw_to_nhwc_kernel(const float* X, float* Y, int N, int C, int H, int W) {
    // Your code:
    // 1. Start simple: give this thread one output element. Work out its n, h, w and c,
    //    and copy one value.
    // 2. When that passes, look at the addresses a warp reads: they are H * W floats
    //    apart.
    // 3. Then let the block collect a tile in shared memory, so that global reads and
    //    writes both run along rows.
}

extern "C" void solve(const float* X, float* Y, int N, int C, int H, int W) {
    // Your code:
    // 1. Choose blocks and threads for the elements (or the tiles) your kernel handles.
    //    C can be as small as 1.
    // 2. Launch the kernel with <<<blocks, threads>>>.
    // 3. Call cudaDeviceSynchronize(), so the result is complete when solve() returns.
}
