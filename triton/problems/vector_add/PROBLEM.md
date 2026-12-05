# Vector add

**Level:** easy   **Teaches:** programs and blocks, `tl.arange` offsets, masks, launching a grid

The Triton version of the CUDA kernels lab's [Vector add](#/gym/gpu/vector_add): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Add two vectors element by element and write the result to `C`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `N` | input |
| `B` | float32 tensor | `N` | input |
| `C` | float32 tensor | `N` | output |
| `N` | int |  | size |

## Formula

```
C[i] = A[i] + B[i]    for i in [0, N)
```

## Example

```
A = [1, 2, 3]
B = [4, 5, 6]
C = [5, 7, 9]
```

## How to think about it in Triton

A Triton program works on a whole block of elements at once. Program `pid` owns the offsets `pid * BLOCK + tl.arange(0, BLOCK)`; the grid has `triton.cdiv(N, BLOCK)` programs. The last block reaches past the end, so every `tl.load` and `tl.store` takes `mask=offs < N`.

There is one add per 12 bytes moved, so the speed limit is memory bandwidth. Triton already turns a contiguous block into wide, coalesced loads; your job is to not get in its way.

## Beat torch.compile

`torch.compile` turns `A + B` into one Triton kernel very much like yours, so the honest goal here is a tie: within a few percent of it and of the copy peak. Try `BLOCK` from 256 to 4096 and `num_warps` 4 or 8 and watch the GB/s.

`gpu-gym bench vector_add` times your kernel and the baseline on the same inputs and prints the ratio.
