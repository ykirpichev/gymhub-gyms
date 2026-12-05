# Embedding lookup

**Level:** easy   **Teaches:** gathers: loading an index, then loading the row it names

The Triton version of the CUDA kernels lab's [Embedding lookup](#/gym/gpu/embedding): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

A language model starts by turning each token id into a vector. For each `i`, copy row `ids[i]` of `table` into row `i` of `out`. This is `torch.nn.functional.embedding`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `ids` | float32 tensor | `N` | input |
| `table` | float32 tensor | `V × D` | input |
| `out` | float32 tensor | `N × D` | output |
| `N` | int |  | size |
| `V` | int |  | size |
| `D` | int |  | size |

`ids` holds whole numbers in `[0, V)` stored as floats. Convert one with `(int)ids[i]`. Both matrices are row-major: `table[v, d]` is at `table[v * D + d]`.

## Formula

```
out[i, d] = table[ids[i], d]
```

## Example

```
ids   = [2, 0, 2]
table = [[ 0,  1],
         [10, 11],
         [20, 21]]

out   = [[20, 21],
         [ 0,  1],
         [20, 21]]
```

## How to think about it in Triton

One program per token. Load the token's id, convert it to an integer, and copy that row of `table` to row `i` of `out`. The row has `D` elements, so use `BLOCK = triton.next_power_of_2(D)` and a mask.

## Beat torch.compile

`table[ids]` compiles to a gather kernel much like yours; tie it. The win comes when the gather is fused with what follows it, as in the "beat torch.compile" track.

`gpu-gym bench embedding` times your kernel and the baseline on the same inputs and prints the ratio.
