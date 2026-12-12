#### Approach

Shift first, then everything is a masked mean. `z = logits[:, :-1]` and `y = tokens[:, 1:]` line up position by
position. A stable log-softmax is `z − max − log Σ exp(z − max)`. Gather the target's log-probability with
`take_along_axis` (after replacing ignored targets with any valid index, so the gather does not fail), zero the
ignored ones, and divide by the number of kept targets.

#### Pitfalls

- No shift: the model is trained to predict the current token, and the loss collapses to near zero.
- Averaging over `B · (T − 1)` including ignored targets: the loss then depends on how much padding the batch had.
- In gradient accumulation, averaging per micro-batch and then over micro-batches weights short micro-batches more
  than a single big batch would. Sum the losses and divide by the total number of kept tokens instead.

**Interview focus:** the shift, the ignore mask, the denominator.

#### Worked solution

```python
import numpy as np


def solve(logits: list[list[list[float]]], tokens: list[list[int]], ignore: int) -> float:
    z = np.asarray(logits, dtype=float)[:, :-1]
    y = np.asarray(tokens)[:, 1:]
    keep = y != ignore
    if not keep.any():
        return 0.0
    z = z - z.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    safe = np.where(keep, y, 0)
    picked = np.take_along_axis(logp, safe[..., None], axis=-1)[..., 0]
    return float(-(picked * keep).sum() / keep.sum())
```
