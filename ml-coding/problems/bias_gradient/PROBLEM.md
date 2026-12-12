# One bias, three examples

One scalar bias is shared across three predictions. Their upstream gradients have different signs.

```python
import numpy as np

upstream = np.array([3., -2., 5.])
local = np.ones_like(upstream)
print(upstream @ local)
```

What is the derivative of the total loss with respect to the shared bias?

Predict the number before running the snippet.
