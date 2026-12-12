# Lesson: gradients by machine

**Interview warm-up**

One scalar bias is shared across three predictions. Their upstream gradients have different signs. How many paths reach the one shared bias?

You have already computed gradients by hand. A reverse-mode engine records operations on a tape and applies their local derivative rules in reverse order. Once you can build that machine yourself, any interview
question of the form "write the backward pass of X" becomes a routine, and so does debugging a gradient that is
silently wrong.

##### The tape

Run the forward pass and append each operation to a list (the **tape**): its inputs, its output, and enough saved
values to differentiate it later. Because each entry only refers to earlier entries, the tape is already in
**topological order**.

```mermaid
flowchart LR
  a["a = 2"] --> m["m = a * b"]
  b["b = -3"] --> m
  m --> s["s = m + c"]
  c["c = 10"] --> s
  s --> t["L = tanh(s)"]
```

The backward pass walks the tape from the end:

1. Set the gradient of the output to 1 and every other gradient to 0.
2. For each entry, last to first, take the gradient of its output (`dL/dout`, "the upstream gradient") and **add** its
   contribution to each input: `grad[input] += upstream * d out / d input`.
3. When the walk finishes, each leaf holds `dL/dleaf`.

The `+=` is the whole trick. A value used twice (`x * x`, a residual connection, a shared embedding) receives a
contribution from each use, and the multivariate chain rule says they add up. Writing `=` instead of `+=` is the most
common bug in hand-written autograd, and it is silent: the code runs and the gradient is just wrong.

| op | forward | contribution to each input |
|---|---|---|
| add | `z = x + y` | `gx += g`, `gy += g` |
| mul | `z = x * y` | `gx += g * y`, `gy += g * x` |
| div | `z = x / y` | `gx += g / y`, `gy += -g * x / y**2` |
| tanh | `z = tanh(x)` | `gx += g * (1 - z**2)` (reuse the saved output) |
| exp | `z = exp(x)` | `gx += g * z` |
| log | `z = log(x)` | `gx += g / x` |
| matmul | `Z = X @ W` | `gX += G @ W.T`, `gW += X.T @ G` |
| sum | `z = X.sum(axis)` | `gX += broadcast(g)` back to the shape of X |

##### Vector-Jacobian products

For tensors you never build a Jacobian. A matrix multiply from `N × D` to `N × H` has a Jacobian with
`N·D·N·H` entries; what you need is only the **vector-Jacobian product** `g @ J`, and for matmul that is the two
small products in the table. Every op in a framework ships its VJP. The shape rule is a good guard: the gradient of a
tensor always has the shape of that tensor. If `gW` comes out as `H × D` you transposed something.

##### Broadcasting runs backwards as a sum

When the forward pass broadcast a bias `b` of shape `(H,)` over a batch `(N, H)`, the bias was used `N` times, so its
gradient is the **sum** of the upstream gradient over the batch. The general rule, which every framework implements as
an "unbroadcast":

- sum over the leading axes the input did not have;
- sum, keeping the axis, over every axis where the input had size 1 and the output did not.

##### Normalization layers

LayerNorm, BatchNorm and RMSNorm are where hand-written backward passes go wrong, because every output depends on every
input of the row through the mean and the variance. For LayerNorm on one row, with
$\hat x = (x - \mu)/\sigma$ and $y = \gamma \hat x + \beta$, the compact result is

$$\frac{\partial L}{\partial x} = \frac{1}{\sigma}\left(g\gamma - \operatorname{mean}(g\gamma) - \hat x \cdot \operatorname{mean}(g\gamma \cdot \hat x)\right)$$

The two subtracted means are the gradient flowing through $\mu$ and through $\sigma$. You will implement it, and the
check in the next section is how you would know it is right.

##### Checking a gradient

A central difference $\big(f(x + h) - f(x - h)\big) / 2h$ has error $O(h^2)$, so with `h = 1e-5` in float64 it agrees
with a correct analytic gradient to 7 or 8 digits. Compare with the **relative error**
$|a - n| / \max(|a|, |n|, \epsilon)$: around `1e-7` is correct, `1e-4` is suspicious for float64, and `1e-2` is a
bug. Check in float64 (float32 round-off swamps the difference), check a few random coordinates of a big tensor, and
keep away from kinks such as ReLU at 0, where the numeric gradient is meaningless.

##### The optimizer step

The optimizer turns gradients into an update. The ones you are expected to write from memory:

| optimizer | state | update |
|---|---|---|
| SGD | none | `w -= lr * g` |
| momentum | `v` | `v = mu * v + g`; `w -= lr * v` |
| Adam | `m`, `v`, step `t` | `m = b1 m + (1 - b1) g`; `v = b2 v + (1 - b2) g²`; `w -= lr * m̂ / (sqrt(v̂) + eps)` |
| AdamW | as Adam | Adam's step, plus `w -= lr * wd * w`, kept **out** of `m` and `v` |

`m̂ = m / (1 - b1^t)` and `v̂ = v / (1 - b2^t)` are the **bias corrections**: `m` and `v` start at zero, so in the first
steps they underestimate the true averages, and dividing by `1 - b^t` undoes exactly that. A side effect worth
remembering: the first Adam step moves every parameter by about `lr`, whatever the size of its gradient.

**L2 regularization is not weight decay for Adam.** Adding `wd * w` to the gradient sends it through `m` and `v`,
so a parameter with large gradients is barely regularized. AdamW applies the decay directly to the weights, which is
why it generalizes better and why it is the default for transformers.

Two more pieces wrap every training loop:

- **Learning-rate schedule.** Linear warmup (Adam's `v` is noisy in the first steps) then cosine decay to a floor.
- **Gradient clipping by global norm.** Compute one norm over all parameters together and, if it exceeds `max_norm`,
  scale every gradient by `max_norm / norm`. Per-tensor clipping changes the direction of the update; global clipping
  only shortens it.

##### Where to go next
- The PyTorch and NumPy course drills the tensor operations used here.
- Andrej Karpathy's *micrograd* builds the same scalar engine in about a hundred lines; *Automatic differentiation in
  machine learning: a survey* (Baydin et al.) is the reference for the theory.
