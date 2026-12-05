# FP16 matmul on Tensor Cores

**Level:** hard   **Teaches:** `tl.dot` on FP16 tiles with an FP32 accumulator (Tensor Cores)

The Triton version of the CUDA kernels lab's [FP16 matmul on Tensor Cores](#/gym/gpu/gemm_fp16): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Multiply two FP16 matrices and write the product in FP32: `C = A @ B`. This is the core of every transformer layer in training and inference. On NVIDIA GPUs since Volta, **Tensor Cores** do a small matrix multiply-accumulate (for example 16 × 16 × 16) in one instruction for a whole warp, an order of magnitude faster than the FP32 CUDA cores of the `matmul` exercise.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float16 tensor | `M × K` | input |
| `B` | float16 tensor | `K × N` | input |
| `C` | float32 tensor | `M × N` | output |
| `M` | int |  | size |
| `N` | int |  | size |
| `K` | int |  | size |

All matrices are row-major. In every test, `M`, `N` and `K` are multiples of 16. `A` and `B` are `torch.float16` tensors and `C` is `torch.float32`.

## Formula

```
C[m, n] = sum over k of float(A[m, k]) * float(B[k, n])     accumulated in FP32
```

## Example

```
A = [[1, 2], [3, 4]]  (FP16)     B = [[0.5, 0], [0, 0.25]]  (FP16)
C = [[0.5, 0.5], [1.5, 1.0]]     (FP32)
```

(The tests use multiples of 16; the example is small to read.)

## How to think about it in Triton

The same loop as matmul, with FP16 tiles. `tl.dot` of two FP16 blocks runs on Tensor Cores and returns FP32 when the accumulator is FP32. All dimensions are multiples of 16, so with block sizes that divide them no masks are needed.

## Beat torch.compile

cuBLAS (behind `torch.matmul` and `torch.compile`) is near the Tensor Core peak here. A plain Triton GEMM with `num_stages=3` and a good block shape reaches 70 to 90 percent of it; autotuning closes more of the gap.

`gpu-gym bench gemm_fp16` times your kernel and the baseline on the same inputs and prints the ratio.
