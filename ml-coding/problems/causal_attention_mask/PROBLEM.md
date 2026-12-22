# Build a causal attention mask

Write `solve(valid)` for a batch of `B` padded token sequences of length `L`.

- `valid`: a `B × L` list of lists of bools (or bool array). `valid[b][t]` is True when position `t` of sequence `b` holds a real token and False when it is padding. Padding can be anywhere (right-padded, left-padded, or holes).

Return a NumPy **bool** array `mask` of shape `(B, L, L)`, indexed `mask[b, i, j]` with `i` the **query** position and `j` the **key** position:

```
mask[b, i, j] = (j <= i) and valid[b][j] and valid[b][i]
```

True means "query `i` may attend to key `j`". A query attends to itself and to earlier real tokens only. A padding query attends to nothing (its row is all False), and a padding key is never attended to (its column is all False).

`L = 0` gives shape `(B, 0, 0)`. An empty batch `valid = []` gives shape `(0, 0, 0)`.

```
solve([[True, True, True], [True, True, False]])
-> array([[[ True, False, False],
           [ True,  True, False],
           [ True,  True,  True]],
          [[ True, False, False],
           [ True,  True, False],
           [False, False, False]]])
```

The LLM gym's [`causal_attention`](#/gym/llm/causal_attention) applies a mask like this on a GPU.

**Follow-ups** (answered in the worked solution)

- How do you combine a causal mask with a padding mask, and what dtype is cheapest?
- What does a sliding-window mask look like, and why does it cap the KV cache?
- How does a prefix-LM mask differ from a causal one?
