# Cross-entropy

**Level:** medium   **Teaches:** looping over a long row in chunks, the online log-sum-exp

The Triton version of the CUDA kernels lab's [Cross-entropy](#/gym/gpu/cross_entropy): the same task and tests, written in Triton and measured against `torch.compile`.

## Task

A language model's training loss compares each row of logits with its target token. For each row `r`, compute the negative log-probability of token `targets[r]` under the softmax of `logits[r, :]` and write it to `loss[r]`. This is `torch.nn.functional.cross_entropy(logits, targets, reduction="none")`.

## Arguments

`solve` receives PyTorch tensors on the GPU (pass them to the kernel as pointers) and plain Python numbers. Write the outputs in place.

| Name | Type | Shape | Role |
| ---- | ---- | ----- | ---- |
| `logits` | float32 tensor | `rows × V` | input |
| `targets` | float32 tensor | `rows` | input |
| `loss` | float32 tensor | `rows` | output |
| `rows` | int |  | size |
| `V` | int |  | size |

`targets` holds whole numbers in `[0, V)` stored as floats. `logits` is row-major: `(r, j)` is at `logits[r * V + j]`. `V` is the vocabulary size, up to about 50,000 in the tests.

## Formula

```
lse[r]  = log(sum over j of exp(logits[r, j]))
loss[r] = lse[r] - logits[r, targets[r]]
```

Computed as written, `exp` overflows to `inf` once a logit passes about 88. Subtract the row's maximum `m` first: `lse = m + log(sum over j of exp(logits[r, j] - m))`. The tests include rows with logits near `1000` and near `-1000`.

## Example

```
logits  = [[1, 2, 3],      targets = [2, 0]
           [0, 0, 0]]

row 0: m = 3, sum = e^-2 + e^-1 + e^0 = 1.5032, lse = 3.4076, loss = 3.4076 - 3 = 0.4076
row 1: lse = log 3 = 1.0986,                                   loss = 1.0986 - 0 = 1.0986
loss = [0.4076, 1.0986]
```

## How to think about it in Triton

A vocabulary of 50,000 does not fit in one block, so loop over the row in chunks. Keep one running maximum and one running sum of exponentials per lane; when a lane sees a larger value, rescale its sum. At the end, combine the lanes and compute `max + log(sum) - logits[target]`.

## Beat torch.compile

`F.cross_entropy` under `torch.compile` reads the logits about twice. An online loop reads them once. On a large vocabulary that is the difference.

`gpu-gym bench cross_entropy` times your kernel and the baseline on the same inputs and prints the ratio.
