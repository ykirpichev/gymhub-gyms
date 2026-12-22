# Cross-entropy

**Level:** medium   **Teaches:** the log-sum-exp trick, online max and sum in one pass, very long rows

**Course:** read [Performance and profiling](#/gym/cuda/performance_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Measure how wrong a language model is. For every position the model gives each word of the vocabulary a score (a logit), and `targets` says which word was the right one. The loss is small when the right word got a high probability, and large when it got a low one.

For each row `r`, turn the scores into probabilities with a softmax and write `-log(probability of the right word)` to `loss[r]`. You never need to store the probabilities: one number per row is enough. This is `torch.nn.functional.cross_entropy(logits, targets, reduction="none")`.

## Example

```
logits  = [[1, 2, 3],      targets = [2, 0]
           [0, 0, 0]]

row 0: m = 3, sum = e^-2 + e^-1 + e^0 = 1.5032
       lse = 3 + log(1.5032) = 3.4076
       the right word is 2, with score 3
       loss = 3.4076 - 3 = 0.4076
row 1: all three words are equally likely
       loss = log 3 = 1.0986

loss = [0.4076, 1.0986]
```

Row 0 again in a single pass, with a running maximum `m` and a running sum `s` that is rescaled when `m` grows:

| Read | `m` | `s` |
| ---- | --- | --- |
| 1    | 1   | 1   |
| 2    | 2   | `1 * e^-1 + 1 = 1.3679` |
| 3    | 3   | `1.3679 * e^-1 + 1 = 1.5032` |

## Arguments

| Name      | Type           | Shape      | Role   |
| --------- | -------------- | ---------- | ------ |
| `logits`  | `const float*` | `rows × V` | input  |
| `targets` | `const float*` | `rows`     | input  |
| `loss`    | `float*`       | `rows`     | output |
| `rows`    | `int`          |            | size   |
| `V`       | `int`          |            | size   |

`targets` holds whole numbers in `[0, V)` stored as floats. `logits` is row-major: `(r, j)` is at `logits[r * V + j]`. `V` is the vocabulary size, up to about 50,000 in the tests.

## Formula

```
lse[r]  = log(sum over j of exp(logits[r, j]))
loss[r] = lse[r] - logits[r, targets[r]]
```

Computed as written, `exp` overflows to `inf` once a logit passes about 88. Subtract the row's maximum `m` first: `lse = m + log(sum over j of exp(logits[r, j] - m))`. The tests include rows with logits near `1000` and near `-1000`.

## How to think about it

This is `row_softmax` with a twist: rows are very long and the output is one number per row, so you never need the probabilities themselves. A simple kernel makes two passes over the row, one for the maximum and one for the sum of exponentials. That reads the logits twice, and the logits are almost all of the memory traffic.

An online version keeps a running maximum `m` and a running sum `s` of `exp(x - m)`. When a new value `x` exceeds `m`, rescale the sum: `s = s * exp(m - x) + 1` and `m = x`. Two partial states `(m1, s1)` and `(m2, s2)` combine the same way: `m = max(m1, m2)`, `s = s1 * exp(m1 - m) + s2 * exp(m2 - m)`. That is one pass, and it is exactly the trick flash attention uses for its softmax (see `causal_attention`).

## In an interview

A row-wise log-sum-exp plus a gather; often asked together with its backward and with very large vocabularies.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why compute the loss from logits with log-sum-exp instead of from softmax probabilities?
- What is the gradient with respect to the logits, and can you produce it in the same kernel?
- With a 150K vocabulary and 8K tokens, the logits alone are 4.9 GB in FP32. How do fused or chunked losses avoid storing them?

## This version and the other one

This is the kernel version: one loss per row from a raw `float*` in CUDA, with a benchmark against memory bandwidth. The LLM gym's `cross_entropy` is the PyTorch version: padding targets of `-100`, label smoothing and a mean over rows.
