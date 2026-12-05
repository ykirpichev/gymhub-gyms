# Matrix transpose

**Level:** easy   **Teaches:** 2D program grids, 2D offsets and masks, stores with a transposed address

The Triton version of the CUDA kernels lab's [Matrix transpose](#/gym/gpu/transpose): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

Write the transpose of `A` into `C`. Row `i` of `A` becomes column `i` of `C`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `A` | float32 tensor | `M × N` | input |
| `C` | float32 tensor | `N × M` | output |
| `M` | int |  | size |
| `N` | int |  | size |

Both matrices are row-major. Element `(i, j)` of `A` is at `A[i * N + j]`. Element `(j, i)` of `C` is at `C[j * M + i]`.

## Formula

```
C[j, i] = A[i, j]
C[j * M + i] = A[i * N + j]    (flat memory)
```

## Example

```
A = [[1, 2, 3],
     [4, 5, 6]]     M = 2, N = 3

C = [[1, 4],
     [2, 5],
     [3, 6]]
```

## How to think about it in Triton

Use a 2D grid: program `(i, j)` owns a `BLOCK_M × BLOCK_N` tile of `A`. Build 2D offsets from `offs_m[:, None]` and `offs_n[None, :]`, load the tile with a 2D mask, and store it to `C` at the transposed address.

In CUDA you stage the tile through shared memory so both the read and the write are coalesced. In Triton the compiler does that staging for you when it sees the transposed store.

## Beat torch.compile

`A.t().contiguous()` is a copy kernel that PyTorch and `torch.compile` both do reasonably well. A tiled Triton transpose should reach the same GB/s; a tie is the target.

`gpu-gym bench transpose` times your kernel and the baseline on the same inputs and prints the ratio.
