#### Combine two summaries

For each chunk, subtract its largest score before exponentiating. At least one exponential then equals one. Add the maximum back after taking the log. Combine that scalar with the running log total using `logaddexp`.

This works for any order of chunks up to floating-point rounding. A worker can send its log total directly. The algorithm visits `N` scores in `O(N)` time and uses temporary space proportional to the largest chunk.

#### Worked solution

```python
import numpy as np


def solve(chunks: list[list[float]]) -> float:
    """Return a single natural-log normalizer for all nonempty chunks."""
    total = -np.inf
    for chunk in chunks:
        if not chunk:
            continue
        scores = np.asarray(chunk, dtype=np.float64)
        peak = scores.max()
        local = peak + np.log(np.exp(scores - peak).sum())
        total = np.logaddexp(total, local)
    return float(total)
```

#### Follow-up answers

- **If two workers send only one number each, what should they send? How can you combine those messages?** Each worker sends the logsumexp of its own scores. Combine two of them with `max(a, b) + log1p(exp(-abs(a - b)))`, which is `np.logaddexp(a, b)`. A worker without scores sends `-inf`.
