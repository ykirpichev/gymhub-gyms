# ReLU

**Level:** easy   **Teaches:** masked loads and stores, elementwise math with `tl.maximum`

The Triton version of the CUDA kernels lab's [ReLU](#/gym/gpu/relu): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Replace every negative value of `A` with 0 and write the result to `C`. Non-negative values pass through unchanged.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `N` | input |
| `C` | float32 tensor | `N` | output |
| `N` | int |  | size |

## Formula

```
C[i] = max(A[i], 0)    for i in [0, N)
```

## Example

```
A = [-1, 0, 2]
C = [ 0, 0, 2]
```

## How to think about it in Triton

The same shape as vector add: one program per block of elements, a mask for the tail. The only new piece is the math, `tl.maximum(x, 0.0)`, which runs on the whole block at once.

## Beat torch.compile

`torch.relu` is already a single pass in eager PyTorch, and `torch.compile` generates the same kernel you will write. The target is a tie at the copy peak.

`gpu-gym bench relu` times your kernel and the baseline on the same inputs and prints the ratio.
