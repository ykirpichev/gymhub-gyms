# FP16 matmul on Tensor Cores

**Level:** hard   **Teaches:** Tensor Cores (WMMA), mixed precision, FP32 accumulation, compute-bound tiling

**Course:** read [Tensor Cores and modern GPUs](#/gym/cuda/architectures_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Multiply two matrices again, `C = A @ B`, but now the inputs are 16-bit floats and you use the GPU's special hardware for this job. A **Tensor Core** multiplies two small tiles (for example 16 × 16) and adds the result to a third in a single instruction for a whole warp. It is about ten times faster than the ordinary cores you used in `matmul`, and it does the heavy work in every transformer.

The inputs are FP16 and the output is FP32. Add up in FP32 as well: a sum kept in FP16 loses too many digits and fails the larger tests.

## Example

```
A = [[1, 2],       B = [[0.5, 0   ],        both FP16
     [3, 4]]            [0,   0.25]]

C[0, 0] = 1*0.5 + 2*0    = 0.5
C[0, 1] = 1*0   + 2*0.25 = 0.5
C[1, 0] = 3*0.5 + 4*0    = 1.5
C[1, 1] = 3*0   + 4*0.25 = 1.0

C = [[0.5, 0.5],
     [1.5, 1.0]]                            FP32
```

The tests use multiples of 16. For a 32 × 32 output, four warps can each own one 16 × 16 tile of `C`.

## Arguments

| Name | Type            | Shape   | Role   |
| ---- | --------------- | ------- | ------ |
| `A`  | `const __half*` | `M × K` | input  |
| `B`  | `const __half*` | `K × N` | input  |
| `C`  | `float*`        | `M × N` | output |
| `M`  | `int`           |         | size   |
| `N`  | `int`           |         | size   |
| `K`  | `int`           |         | size   |

All matrices are row-major. In every test, `M`, `N` and `K` are multiples of 16.

## Formula

```
C[m, n] = sum over k of float(A[m, k]) * float(B[k, n])     accumulated in FP32
```

## How to think about it

The product of two FP16 numbers is exact in FP32, so the only rounding allowed is in the sum. **Accumulate in FP32.** A kernel that sums in FP16 fails the larger tests: with `K = 4096`, the running sum's FP16 rounding error is far above the tolerance. Tensor Core instructions take FP16 inputs and keep an FP32 accumulator, which is exactly this contract.

In CUDA, start with the **WMMA API** (`#include <mma.h>`, namespace `nvcuda::wmma`): each warp owns one 16 × 16 tile of `C` as an accumulator *fragment*, loops over `K` in steps of 16, loads a 16 × 16 tile of `A` and of `B` into matrix fragments with `load_matrix_sync`, calls `mma_sync`, and finally stores with `store_matrix_sync`. That alone beats the FP32 `matmul` many times over. Then apply what `matmul` taught: stage tiles of `A` and `B` in shared memory so several warps reuse them, give each warp several output tiles, and double-buffer.

The roofline: `4096³` takes `2 × 4096³ = 137` GFLOP. Compare your TFLOP/s with your GPU's FP16 Tensor Core peak, not its FP32 peak.

## Targets

`gpu-gym bench gemm_fp16` prints your TFLOP/s and the time of `torch.matmul` on the same FP16 inputs, which is cuBLAS on Tensor Cores: the number a production kernel is held to.

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case |
| Silver | Within 4 times the time of cuBLAS on the benchmark (`4096 × 4096 × 4096`) |
| Gold | Within 2 times the time of cuBLAS |

A WMMA kernel with one warp per output tile, straight from global memory, is bronze. Silver takes shared-memory tiles reused by several warps, a few output tiles per warp, wide loads and prefetching. Gold takes the same design tuned to your GPU: larger tiles and fewer barriers.

## In an interview

Tensor Core questions check that you know the precision contract (FP16 or BF16 in, FP32 accumulate) and the data movement around the instruction.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why are the products exact in FP32, and where does the error come from?
- What would change for BF16 inputs, and for FP8 with per-tensor scales?
- How would you handle `M`, `N` or `K` that are not multiples of 16?
- Your kernel reaches 40% of the Tensor Core peak. What limits it? (Shared-memory bandwidth, too few warps in flight, no double buffering, the epilogue.)
