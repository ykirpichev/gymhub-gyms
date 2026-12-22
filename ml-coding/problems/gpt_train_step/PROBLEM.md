# Every gradient of a small GPT

You have written the [forward pass](#/gym/ml-coding/gpt_forward), the [LayerNorm gradient](#/gym/ml-coding/layernorm_backward) and the [attention gradient](#/gym/ml-coding/attention_backward). Put them together: one function that a training loop can call.

Write `solve(tokens, w, n_heads)`. `tokens` is a `B × T` batch of ids with `T >= 2`. `w` has the layout of the forward-pass exercise:

- `wte` (`V × D`), `wpe` (`Tmax × D`, `Tmax >= T`), `lnf_g` and `lnf_b` (`D`);
- `blocks`, a list of dicts with `ln1_g`, `ln1_b`, `wq`, `wk`, `wv`, `wo`, `ln2_g`, `ln2_b`, `w1` (`D × F`), `b1` (`F`), `w2` (`F × D`), `b2` (`D`).

```
x = wte[tokens] + wpe[0:T]
for each block:
    x = x + attention(layernorm(x, ln1_g, ln1_b))           # causal, split into n_heads heads, then @ wo
    x = x + gelu(layernorm(x, ln2_g, ln2_b) @ w1 + b1) @ w2 + b2
logits = layernorm(x, lnf_g, lnf_b) @ wte.T
```

`layernorm(z, g, b) = (z - mean) / sqrt(var + 1e-5) * g + b` over the last axis, with the biased variance. `gelu(z) = 0.5 z (1 + tanh(sqrt(2/pi) (z + 0.044715 z³)))`.

The loss is the mean cross-entropy of predicting `tokens[b, t + 1]` from `logits[b, t]`, over all `B · (T - 1)` pairs.

Return `(loss, grads)`. `grads` has the same keys and nesting as `w`, with arrays of the same shapes.

Write a gradient check first. It turns one hard problem into six small ones:

```python
def numeric(f, a, index, h=1e-5):       # f() recomputes the loss from the arrays
    old = a[index]
    a[index] = old + h; up = f()
    a[index] = old - h; down = f()
    a[index] = old
    return (up - down) / (2 * h)
```

**Follow-ups** (answered in the worked solution)

- How do you check gradients of a model with a billion parameters?
- Where does activation checkpointing cut this code?
