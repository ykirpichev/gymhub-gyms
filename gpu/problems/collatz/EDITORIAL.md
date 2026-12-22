#### The idea
One value per thread is correct, and wastes half of the lanes: a warp loops until its slowest lane is done. The best fix
here is a shorter loop. After `3n + 1` the number is always even, and all its halvings are one shift by the count of
trailing zero bits. The loop then runs once per *odd* number on the path, about a third of the steps.

#### A solution
```cuda
__global__ void collatz_kernel(const int* A, int* S, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    unsigned long long n = A[i];
    int steps = __ffsll(n) - 1;          // trailing zero bits: that many halvings in one shift
    n >>= steps;
    while (n != 1) {                     // n is odd here
        n = 3 * n + 1;
        int z = __ffsll(n) - 1;
        n >>= z;
        steps += z + 1;
    }
    S[i] = steps;
}

extern "C" void solve(const int* A, int* S, int N) {
    collatz_kernel<<<(N + 255) / 256, 256>>>(A, S, N);
    cudaDeviceSynchronize();
}
```

#### What it costs
Almost no memory traffic: 8 bytes per value. The time is integer arithmetic, 64 bits wide, which the GPU does in several
32-bit instructions. Measured on a Jetson Orin with the benchmark's million values:

| Version | Time |
|---|---|
| one value per thread, one step per iteration | 10.1 ms |
| each lane moves on to its next value when it is done | 9.9 ms |
| the same, but lanes reload together every 8 steps | 11.7 ms |
| all halvings in one shift (above) | 5.0 ms |
| both: one shift, and lanes that move on | 5.0 ms |

Balancing the lanes should have saved half of the time on paper, and it saved almost nothing. A lane that moves on makes
the other 31 wait while it stores and loads, and with 32 lanes that happens every few iterations. Reloading in batches needs
extra instructions in every step to keep finished lanes still, and the loop body is so short that they cost more than
the idle lanes did. Balancing pays when one iteration is expensive compared with fetching new work, as in ray tracing.

#### Pitfalls
- A 32-bit `n`: 113383 climbs past 2³¹ and 159487 past 2³². The count is wrong, or the loop never ends.
- `3 * A[i] + 1` computed in `int` before it is stored in a 64-bit variable: convert first.
- `__ffsll` counts from 1. Forgetting the `- 1` shifts out the lowest set bit.

#### Follow-up answers

- **Is `n % 2 ? 3 * n + 1 : n / 2` a divergent branch?** Usually not. Both sides are a few cheap instructions, so the compiler computes both and selects one. The divergence in this kernel comes from the loop's exit condition, which cannot be turned into a select.
- **How would you measure lane utilization in a profiler?** Nsight Compute reports the average number of active threads per warp for each kernel, and per source line. A value near 32 means no divergence; here you would see about half of that. Without a profiler, count iterations per lane and compare the sum with 32 times the warp's maximum.
- **Would sorting the inputs help? By what key?** It helps if lanes of a warp get similar loop lengths, so the ideal key is the step count itself, which is what you are computing. Sorting by a cheap estimate is worth it when the loop is long and the estimate is good. Here the count jumps around between neighbouring values, and the sort would cost more than the kernel.
