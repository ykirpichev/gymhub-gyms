#### What the profile says about the starter
The starter launches `ceil(1024 / 256) = 4` blocks. On any GPU with more than 4 SMs, most SMs get no work at all, and
the ones that do run 8 warps each. Nsight Compute shows this in three places: the launch statistics (a grid smaller
than the number of SMs, a fraction of a wave), the occupancy section (achieved occupancy of a few percent), and the
throughput section (both SM busy and memory busy far from their peaks). The main stall is `long_scoreboard`: each warp
waits for a load and no other warp is there to run meanwhile.

The access pattern makes it worse. In one iteration the 32 lanes of a warp read addresses `cols * 4` bytes apart, so
each load instruction touches 32 sectors and uses 4 of every 32 bytes it fetched. With few warps per SM some of
those sectors are still in L1 at the next iteration, which is the only reason the starter is not even slower; with a
large grid they would be evicted first.

#### The fix
One block per row: 1024 blocks of 256 threads. Thread `t` reads columns `t`, `t + 256`, `t + 512` and so on, so a
warp reads 128 consecutive bytes per instruction (four full sectors). Each thread keeps a running sum, the warp adds
its 32 sums with shuffles, and the block adds its 8 warp sums through shared memory. When the row length is a multiple
of 4, reading `float4` cuts the number of load instructions by four.

```cuda
#include <cuda_runtime.h>

__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void row_sums_kernel(const float* __restrict__ X, float* __restrict__ out, int rows, int cols) {
    const float* row = X + (size_t)blockIdx.x * cols;
    float sum = 0.0f;
    if ((cols & 3) == 0) {                         // every row starts on a 16-byte boundary
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) {
            float4 v = row4[c];
            sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += row[c];
    }
    __shared__ float part[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < blockDim.x / 32 ? part[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

extern "C" void solve(const float* X, float* out, int rows, int cols) {
    row_sums_kernel<<<rows, 256>>>(X, out, rows, cols);
    cudaDeviceSynchronize();
}
```

#### What the profile says after the fix
Memory busy is now the high number and SM busy the low one: the kernel is memory-bound, as a sum must be (it does one
add per 4 bytes read). The bench's `memory` line should be a large share of the copy peak. The remaining gap to
`torch.sum` is usually the tail: 1024 blocks are a little over or under one full wave on many GPUs, and the last
partial wave leaves SMs idle.

#### Pitfalls
- Fixing only the grid (more, smaller blocks of one thread per row) does not help: there are only 1024 rows. The
  parallelism has to come from inside each row.
- Fixing only the access pattern with one warp per row and 32 threads per block works, but 1024 warps spread thinly;
  check the occupancy number before and after.
- `float4` on a row that does not start on a 16-byte boundary is undefined behaviour. The `cols % 4` test is what
  makes the cast safe here.
- Reading the profiler's `memory busy` without its duration: a kernel can be "90% memory busy" for a very short time
  and still lose to a kernel that does less work.

#### Complexity
Each element is read once: `rows * cols * 4` bytes, 128 MiB here. The time cannot be lower than that divided by the
copy bandwidth the bench prints: about 0.045 ms at 3 TB/s (an H100), 0.67 ms at 200 GB/s (a Jetson Orin).

#### Follow-up answers

- **The starter launches 4 blocks of 256 threads for this input. What fraction of an H100's 132 SMs does any work?** 4 of 132 SMs, about 3%.
- **In the starter, how many bytes apart are the addresses that neighbouring threads of a warp read? How many 32-byte sectors does one warp-wide load touch, and how many of those bytes are used in that instruction?** One full row: `32768 × 4 = 131,072` bytes. The load touches 32 different sectors, one per lane, so 1,024 bytes are fetched and 128 are used, 12.5%.
- **Why can L1 hide part of that waste for a small grid and not for a large one?** The next 7 columns of each row are in the sector that was just fetched. With 256 threads per SM those sectors fit in L1, so 7 of 8 loads hit. With many more rows per SM, the sectors are evicted before their thread returns to them, and each load goes to memory again.
- **Your fixed kernel reads 128 MiB. At your GPU's copy bandwidth, what is the fastest it could possibly run?** 134 MB divided by the copy bandwidth the bench prints: about 0.045 ms at 3 TB/s, or 0.67 ms at 200 GB/s. The kernel only reads, so it can come close to that.
