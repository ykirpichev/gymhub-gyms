# Cross-entropy at Llama scale

**Level:** hard   **Teaches:** looping over a long row in chunks, the online log-sum-exp

**The boss of Row kernels.** Every idea in the track meets here: one program per row, a safe `other=`, a stable
max-subtracted sum, and a row far too long for one block. Solve it and the whole track counts as done, so if you
already know this material, start here. Medals compare your time with `torch.compile` on the same machine:
🥉 bronze for passing, 🥈 silver at 0.67x its speed, 🥇 gold when you match or beat it.

The Triton version of the CUDA kernels lab's [Cross-entropy](#/gym/gpu/cross_entropy), scaled up to a Llama 3
vocabulary and measured against `torch.compile`.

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

`targets` holds whole numbers in `[0, V)` stored as floats. `logits` is row-major: `(r, j)` is at `logits[r * V + j]`. `V` is the vocabulary size: up to 128,256 (Llama 3's vocabulary) in the tests and the benchmark, which runs 256 rows of it.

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

A vocabulary of 128,256 does not fit in one block, so loop over the row in chunks. Keep one running maximum and one running sum of exponentials per lane; when a lane sees a larger value, rescale its sum. At the end, combine the lanes and compute `max + log(sum) - logits[target]`.

## Beat torch.compile

`F.cross_entropy` under `torch.compile` reads the logits about twice. An online loop reads them once. On a large vocabulary that is the difference.

`gpu-gym bench cross_entropy` times your kernel and the baseline on the same inputs and prints the ratio.
