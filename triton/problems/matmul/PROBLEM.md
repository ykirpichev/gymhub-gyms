# Matrix multiply

**Level:** medium   **Teaches:** `tl.dot`, tiles of `M`, `N` and `K`, the FP32 precision flag

The Triton version of the CUDA kernels lab's [Matrix multiply](#/gym/gpu/matmul): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Multiply `A` by `B` and write the product to `C`. Each output is the dot product of a row of `A` with a column of `B`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `M × K` | input |
| `B` | float32 tensor | `K × N` | input |
| `C` | float32 tensor | `M × N` | output |
| `M` | int |  | size |
| `N` | int |  | size |
| `K` | int |  | size |

All matrices are row-major. `A[m, k]` is at `A[m * K + k]`, `B[k, n]` is at `B[k * N + n]`, and `C[m, n]` is at `C[m * N + n]`.

## Formula

```
C[m, n] = sum over k in [0, K) of A[m, k] * B[k, n]
```

## Example

```
A = [[1, 2],     B = [[5, 6],
     [3, 4]]          [7, 8]]

C[0, 0] = 1*5 + 2*7 = 19
C[0, 1] = 1*6 + 2*8 = 22
C[1, 0] = 3*5 + 4*7 = 43
C[1, 1] = 3*6 + 4*8 = 50

C = [[19, 22],
     [43, 50]]
```

## How to think about it in Triton

Program `(i, j)` owns a `BLOCK_M × BLOCK_N` tile of `C`. Loop over `K` in steps of `BLOCK_K`: load a tile of `A` and one of `B` with masks, and accumulate `tl.dot(a, b)` into an FP32 accumulator. Store the tile once at the end.

By default `tl.dot` on float32 uses TF32, which is about 1e-3 off. This problem's tolerance needs `input_precision="ieee"`.

## Beat torch.compile

`torch.matmul` calls cuBLAS, and `torch.compile` usually keeps it. Matching cuBLAS in FP32 is hard; within 20 to 30 percent is a good result. The Triton matmul tutorial adds grouped program ordering and autotuning to get there.

`gpu-gym bench matmul` times your kernel and the baseline on the same inputs and prints the ratio.
