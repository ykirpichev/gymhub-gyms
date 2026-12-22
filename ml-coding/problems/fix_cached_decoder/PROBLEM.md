# Repair a decoder with a KV cache

This decoder generates fluent text for a few tokens and then falls apart. The training code, which runs the whole sequence at once, is fine with the same weights. Nothing crashes. The starter is the inference code: find its bugs.

`Decoder(w, n_heads, n_kv_heads, max_len, base=10000.0)` holds one sequence. Its rule is simple: **however a sequence is cut into chunks, `feed` returns the same logits as one call with all tokens.**

- `feed(tokens)`: append 1 or more tokens and return their logits, `len(tokens) × V`.
- `truncate(n)`: keep the first `n` tokens and forget the rest. Speculative decoding uses it to drop rejected tokens.

The model has one attention layer. For the full sequence `x = wte[tokens]` of `T × D`:

```
Q = x @ wq, split into n_heads heads of width d         # head h: columns h*d .. (h+1)*d - 1
K, V = x @ wk, x @ wv, split into n_kv_heads heads      # query head h uses key/value head h // (n_heads // n_kv_heads)
rotate Q and K by position with RoPE                    # as in the rope_apply exercise, base `base`
A = causal attention, scores divided by sqrt(d)
logits = (x + merge_heads(A) @ wo) @ wte.T
```

The [RoPE exercise](#/gym/ml-coding/rope_apply) defines the rotation. `rope` in the starter is correct, given the right positions.

Results are compared with a full forward pass in float64 to a relative error of `1e-6`. The cache must stay a cache: `feed` with one token may not recompute earlier keys and values.

Do not read the code line by line first. Write a test that feeds the same 6 tokens as `[6]`, `[1] * 6` and `[2, 3, 1]`, and see which logits differ and from which position on.

**Follow-ups** (answered in the worked solution)

- Why did nobody notice in a test with one prompt and one generated token?
- How would you test this in a real inference engine?
