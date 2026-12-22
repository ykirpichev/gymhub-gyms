# Language-model mechanics in NumPy

A model that generates one token at a time must reproduce what it computed on the whole sequence during training. This program checks that for one attention head.

```python
import numpy as np

rng = np.random.default_rng(0)
q, k, v = rng.normal(size=(3, 5, 4))  # 5 tokens, width 4

def attend(q, k, v, mask):
    scores = np.where(mask, q @ k.T / np.sqrt(q.shape[-1]), -np.inf)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True) @ v

full = attend(q, k, v, np.tri(5, dtype=bool))
steps = [attend(q[t : t + 1], k[: t + 1], v[: t + 1], True) for t in range(5)]
print("cached equals full:", np.allclose(full, np.concatenate(steps)))

changed = k.copy()
changed[4] += 100  # a later token changes
again = attend(q, changed, v, np.tri(5, dtype=bool))
print("rows that moved:", np.flatnonzero(~np.isclose(full, again).all(axis=1)))
```

The program prints:

```text
cached equals full: True
rows that moved: [4]
```

Only the row of the changed token moved. That is what a causal mask promises, and changing a later token is how you test it.

#### Masks

In `scores[i, j]`, row `i` is the token that asks and column `j` the token it looks at. A **causal** mask allows `j <= i`. A **padding** mask must hide the padded columns. Rows of padded queries still produce an output, so exclude them from the loss as well. A row with no allowed position gives `0 / 0`; decide what it returns.

#### The KV cache

Keys and values of earlier tokens never change, so a decode step computes one query and reuses the rest. Step `t` costs `O(t)` instead of `O(t²)`. Positions and masks must count the cached tokens too, which is where cached decoders usually break.

#### Tokenizers

Byte-pair encoding starts from characters or bytes. Training counts adjacent pairs, merges the most frequent one everywhere, and repeats. Encoding replays the merges in the order they were learned. The tie rule is part of the tokenizer.

#### Sampling

Divide the logits by the temperature, keep the `k` largest, then keep the smallest set that reaches probability `p`, renormalize, and draw. Changing the order of these steps changes the result.

#### Batches

Rows of different lengths need padding, and padding wastes compute. Sort by length to reduce it, or pack several documents into a row with a mask that keeps them apart.
