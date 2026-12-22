# Embedding lookup

**Level:** easy   **Teaches:** gathers, one block per output row, coalescing along the row

**Course:** read [How the GPU runs your threads](#/gym/cuda/execution_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

A language model starts by turning each token id into a vector: it looks the id up in a big table with one row per word. Do that lookup. For each `i`, copy row `ids[i]` of `table` into row `i` of `out`. PyTorch calls this `torch.nn.functional.embedding`.

There is nothing to compute. The whole exercise is about which thread copies which number, because that decides how fast the GPU can read.

## Example

```
ids   = [2, 0, 2]        N = 3 tokens
table = [[ 0,  1],       V = 3 rows, D = 2 numbers per row
         [10, 11],
         [20, 21]]

out   = [[20, 21],       row 2 of the table
         [ 0,  1],       row 0
         [20, 21]]       row 2 again: ids can repeat
```

## Arguments

| Name    | Type           | Shape   | Role   |
| ------- | -------------- | ------- | ------ |
| `ids`   | `const float*` | `N`     | input  |
| `table` | `const float*` | `V × D` | input  |
| `out`   | `float*`       | `N × D` | output |
| `N`     | `int`          |         | size   |
| `V`     | `int`          |         | size   |
| `D`     | `int`          |         | size   |

`ids` holds whole numbers in `[0, V)` stored as floats. Convert one with `(int)ids[i]`. Both matrices are row-major: `table[v, d]` is at `table[v * D + d]`.

## Formula

```
out[i, d] = table[ids[i], d]
```

## How to think about it

There is no arithmetic at all. The kernel is a copy, so its speed is how close it gets to the memory bandwidth.

The rows of `table` that you read are scattered, but each row is contiguous. Neighbouring threads should therefore work on neighbouring `d` inside the same row, not on neighbouring `i`. If thread `t` handled token `t` and looped over `d`, the 32 threads of a warp would read 32 different rows at once and every load would touch a different cache line.

The same gather appears inside mixture-of-experts layers, where tokens are grouped by the expert they are routed to (see `moe_matmul`).

## In an interview

A gather: each output row copies one table row. The question is about coalescing and the backward pass.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Map threads so a warp copies one row with coalesced loads. What if the row is 4096 floats?
- Write the backward. Why does it need atomics or a sort when token ids repeat?
- How is a vocabulary of 150K tokens split across GPUs in tensor parallelism?
