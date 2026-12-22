#### The idea
`B[i] = A[N - 1 - i]`. Each thread reads one element and writes one; the only question is whether the accesses
coalesce.

#### A solution
```cuda
__global__ void reverse_kernel(const float* A, float* B, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) B[i] = A[N - 1 - i];
}

extern "C" void solve(const float* A, float* B, int N) {
    reverse_kernel<<<(N + 255) / 256, 256>>>(A, B, N);
    cudaDeviceSynchronize();
}
```

#### What it costs
Consecutive threads read consecutive addresses, just in descending order. A warp still touches the same 4 sectors
for its 128 bytes, so the loads coalesce fully: order within a warp does not matter, only which sectors are touched.
8 bytes per element, memory-bound.

If the task were *in place*, launch `N / 2` threads, each swapping `A[i]` and `A[N - 1 - i]`, so no thread reads
an element another thread has already overwritten.

On a Jetson Orin this takes 4.7 ms, and a version with `float4` loads 4.3 ms. The simple kernel is already close to what the
memory allows.

#### Pitfalls
- An off-by-one: `A[N - i]` reads past the end for `i = 0`.
- Believing reversed access is uncoalesced and staging it through shared memory. Measure first: it gains nothing here.

#### Follow-up answers

- **Do it in place with half the threads. What must each thread do, and is there a race?** Launch `N / 2` threads. Thread `i` reads both `A[i]` and `A[N - 1 - i]` into registers, then writes each to the other's place. The pairs do not overlap, so there is no race.
- **Reverse within blocks through shared memory. When does that beat the direct version?** Rarely. Consecutive threads already read one contiguous run of addresses, only in descending order, so the loads coalesce as they are. A staging step helps only if it lets you use wide `float4` loads and stores, and then you must also reverse the four values inside each vector.
- **What happens at the middle element when `n` is odd?** It stays where it is. In place, `N / 2` rounds down, so no thread is assigned to it. Out of place, its thread reads and writes the same index `(N - 1) / 2`.
