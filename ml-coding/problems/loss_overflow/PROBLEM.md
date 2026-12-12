# The right label gets zero probability

A classifier scores two labels 2,000 points apart. The target is the lower-scoring one.

```python
import numpy as np

scores = np.array([1000., -1000.])
z = scores - scores.max()
loss = np.log(np.exp(z).sum()) - z[1]
print(loss)
```

What loss does this code report in float64?

Predict the number before running the snippet.
