# SAXPY

**Level:** easy   **Teaches:** scalar arguments, fused multiply-add, counting bytes

The Triton version of the CUDA kernels lab's [SAXPY](#/gym/gpu/saxpy): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Scale `A` by the number `alpha`, add `B`, and write the result to `C`. The name comes from BLAS: Single-precision A times X Plus Y.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `N` | input |
| `B` | float32 tensor | `N` | input |
| `C` | float32 tensor | `N` | output |
| `alpha` | float |  | scalar |
| `N` | int |  | size |

`alpha` is passed by value, not as a pointer.

## Formula

```
C[i] = alpha * A[i] + B[i]    for i in [0, N)
```

## Example

```
alpha = 2
A = [1, 2]
B = [3, 4]
C = [2*1 + 3, 2*2 + 4] = [5, 8]
```

## How to think about it in Triton

`alpha` is a plain Python float; pass it to the kernel like any other argument and Triton specializes on its type. One program computes `alpha * a + b` for a block and stores it.

Count the bytes: one read of `A`, one of `B`, one write of `C`, 12 bytes per element. Two separate kernels (`C = alpha * A`, then `C += B`) would move 20.

## Beat torch.compile

Eager PyTorch written as `alpha * A + B` launches two kernels and writes a temporary; `torch.compile` fuses them into one, as you will. Aim to tie the compiled version and beat the eager one by about 1.6x.

`gpu-gym bench saxpy` times your kernel and the baseline on the same inputs and prints the ratio.
