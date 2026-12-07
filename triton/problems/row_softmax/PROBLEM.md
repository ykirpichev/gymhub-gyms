# Row softmax

**Level:** medium   **Teaches:** one program per row, `tl.max` and `tl.sum` along a block, numerically safe softmax

**This one starts from working code.** The starter is a correct softmax written as three kernels. Submit it as
it is: it passes the tests but not the speed bar. Then Bench it, and climb the **Ladder** above this statement:
each rung opens one idea and a speed target, measured against `torch.compile` on your own GPU. The exercise counts
as solved at the first rung, when you tie `torch.compile`; a one-pass kernel is close to 2x faster.

The Triton version of the CUDA kernels lab's [Row softmax](#/gym/gpu/row_softmax), measured against `torch.compile`, with extra tests for masks and huge values and a 4,096 × 4,096 benchmark.

## Task

Turn each row of `X` into probabilities: take `exp` of every value, then divide by the row's total. Write the result to `Y`. Every row of `Y` sums to 1.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `X` | float32 tensor | `rows × cols` | input |
| `Y` | float32 tensor | `rows × cols` | output |
| `rows` | int |  | size |
| `cols` | int |  | size |

Both matrices are row-major. Element `(r, c)` is at `X[r * cols + c]`.

## Formula

```
For each row `r`, let `m = max over c of X[r, c]`. Then

```
Y[r, c] = exp(X[r, c] - m) / sum over k of exp(X[r, k] - m)
```

Subtracting `m` does not change the answer (it cancels between the top and the bottom), but it keeps `exp` from overflowing. `exp(100)` is `inf` in float32, and `exp(100 - 100)` is 1.
```

## Example

```
X = [[1, 2, 3]]
m = 3
exp(X - m) = [0.1353, 0.3679, 1.0000]    sum = 1.5032
Y = [[0.0900, 0.2447, 0.6652]]
```

## How to think about it in Triton

One program per row. With `BLOCK = triton.next_power_of_2(cols)` the whole row fits in one block: load it with `other=-inf` for the masked lanes, subtract the row max, exponentiate, divide by the sum. The row is read once and written once.

## Beat torch.compile

Eager PyTorch already has a fused softmax kernel, and `torch.compile` generates one like yours. The goal is to tie it at memory bandwidth. This is also the classic first Triton tutorial, worth writing yourself before reading it.

`gpu-gym bench row_softmax` times your kernel and the baseline on the same inputs and prints the ratio.
