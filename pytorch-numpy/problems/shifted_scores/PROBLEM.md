# Two winners at a thousand

Two classes tie at the top. A third is far behind. The serving code shifts the scores before taking exponentials.

```python
import numpy as np

scores = np.array([1000., 1000., 0.])
weights = np.exp(scores - scores.max())
print(weights[0] / weights.sum())
```

**What probability does the first class receive in float64?**
