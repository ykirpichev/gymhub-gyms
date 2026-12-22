# Row softmax

**Level:** medium   **Teaches:** one block per row, shared-memory reductions, numerically stable softmax

**Course:** read [Performance and profiling](#/gym/cuda/performance_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Turn each row of scores into probabilities. Take `exp` of every value, so everything becomes positive, then divide by the row's total, so the row sums to 1. A language model does this to its scores before it picks the next word.

Every row is separate, but inside a row no output can be written until the whole row has been read: each one needs the row's total.

## Example

```
X = [[1, 2, 3]]

1. largest value       m = 3
2. exp(X - m)          [0.1353, 0.3679, 1.0000]
3. their sum           1.5032
4. divide              Y = [[0.0900, 0.2447, 0.6652]]
```

Without step 1, a row such as `[100, 101, 102]` would compute `exp(102)`, which is `inf` in float32. Subtracting the largest value first gives the same answer without the overflow.

## Arguments

| Name   | Type          | Shape         | Role   |
| ------ | ------------- | ------------- | ------ |
| `X`    | `const float*` | `rows × cols` | input  |
| `Y`    | `float*`       | `rows × cols` | output |
| `rows` | `int`          |               | size   |
| `cols` | `int`          |               | size   |

Both matrices are row-major. Element `(r, c)` is at `X[r * cols + c]`.

## Formula

For each row `r`, let `m = max over c of X[r, c]`. Then

```
Y[r, c] = exp(X[r, c] - m) / sum over k of exp(X[r, k] - m)
```

Subtracting `m` does not change the answer (it cancels between the top and the bottom), but it keeps `exp` from overflowing. `exp(100)` is `inf` in float32, and `exp(100 - 100)` is 1.

## How to think about it

Each row needs three passes over its values: find the max, add up the exponentials, then write the output. Rows do not depend on each other. Values within a row do, because every output needs the row's max and sum.

That suggests giving each row to a group of threads that cooperate: they split the columns, each thread reduces its share, and the group combines the partial results. One thread per row works too. It is the simplest correct version and a good first step, but it is slow on wide rows.

## In an interview

The bridge from reductions to model kernels: two reductions and an elementwise pass per row, with numerical stability.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why subtract the row max? What breaks without it for logits around 100?
- How many times does your kernel read the row from memory, and can you get it to one?
- What is the online softmax, and how does flash attention use it?
