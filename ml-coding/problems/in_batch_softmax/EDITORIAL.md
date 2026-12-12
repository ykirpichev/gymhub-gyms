#### Approach

One matrix product gives every query-item score in the batch; the diagonal holds the positives and every
off-diagonal entry is a negative. The loss is a row-wise cross-entropy against the diagonal, so compute a stable
log-sum-exp per row and subtract the diagonal.

#### The logQ correction

An item that appears in a batch with probability `Q(j)` is a negative far more often if it is popular. Without a
correction the model learns to push popular items down for every query. Subtracting `log Q(j)` raises the logits of
rare items and lowers those of popular ones *in the loss only*; at serving time you use the plain dot product. The
correction is what makes the batch softmax a consistent estimate of the full softmax over the catalog.

#### Pitfalls

- Temperature too high: the logits are nearly uniform and the gradient is weak; too low: training is unstable. Values
  around 0.05 are common for normalized embeddings.
- Duplicate items in a batch become false negatives; mask them.

**Interview focus:** where the negatives come from, temperature, and popularity bias.

#### Worked solution

```python
import numpy as np


def solve(
    q: list[list[float]],
    d: list[list[float]],
    tau: float,
    logq: list[float] | None,
) -> float:
    queries = np.asarray(q, dtype=float)
    documents = np.asarray(d, dtype=float)
    s = queries @ documents.T / tau
    if logq is not None:
        s = s - np.asarray(logq, dtype=float)[None, :]
    m = s.max(axis=1, keepdims=True)
    shifted = s - m
    return float((np.log(np.exp(shifted).sum(axis=1)) - np.diag(shifted)).mean())
```
