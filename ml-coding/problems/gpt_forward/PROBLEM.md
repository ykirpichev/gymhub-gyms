# A GPT forward pass

A model conversion passed every shape check. Build a CPU reference that can reveal a missing residual connection or a misaligned causal mask.

Compute the logits of a small GPT-2-style model for a token sequence.

- `tokens`: `T` token ids; `n_heads`: the number of heads (`D` divisible by it).
- `w["wte"]` (`V × D`) token embeddings, `w["wpe"]` (`Tmax × D`) learned position embeddings, `w["lnf_g"]`,
  `w["lnf_b"]` the final LayerNorm, and `w["blocks"]`, a list of blocks, each a dict with `ln1_g`, `ln1_b`, `wq`, `wk`,
  `wv`, `wo` (`D × D`), `ln2_g`, `ln2_b`, `w1` (`D × F`), `b1` (`F`), `w2` (`F × D`), `b2` (`D`).

```
x = wte[tokens] + wpe[0:T]
for each block:
    x = x + attention(layernorm(x, ln1_g, ln1_b))           # causal, n_heads heads, then @ wo
    x = x + gelu(layernorm(x, ln2_g, ln2_b) @ w1 + b1) @ w2 + b2
logits = layernorm(x, lnf_g, lnf_b) @ wte.T                  # tied unembedding
```

`layernorm(z, g, b) = (z - mean) / sqrt(var + 1e-5) * g + b` over the last axis (biased variance).
`gelu(z) = 0.5 z (1 + tanh(sqrt(2/pi) (z + 0.044715 z³)))`. Attention is as in the decoder-block exercise: split the
`D` columns into heads, causal scaled dot-product attention per head, merge, project with `wo`. Return the `T × V`
logits.
